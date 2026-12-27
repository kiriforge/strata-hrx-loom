#include "hrx_hal_runtime.h"
#include "hrx_inst_prefetch.h"
#include "hrx_kernel_cache.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/numa.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/init.h"
#include "loomc/compile.h"
#include "loomc/iree.h"
#include "loomc/launch_config.h"
#include "loomc/loomc.h"
#include "loomc/target/amdgpu.h"
#include "loomc/target/amdgpu/iree_hal.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef COBJMACROS
#define COBJMACROS
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <intrin.h>
#endif

static double now_us(void) {
#ifdef _WIN32
  static double qpc_inv_us = 0.0;
  if (qpc_inv_us == 0.0) {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    qpc_inv_us = f.QuadPart > 0 ? (1e6 / (double)f.QuadPart) : 1.0;
  }
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart * qpc_inv_us;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
#endif
}

// Hybrid spin-then-sleep semaphore wait to avoid OS idle wakeup latency (~0.3-0.4 ms/round).
// Controlled by STRATA_HRX_POLL_US (default: 30000 us = 30 ms; set 0 to disable).
static iree_status_t hrx_hal_sem_wait_hybrid(iree_hal_semaphore_t* sem, uint64_t target_val) {
  static double poll_us_cached = -1.0;
  if (poll_us_cached < 0.0) {
    const char* ep = getenv("STRATA_HRX_POLL_US");
    double v = (ep && ep[0] != '\0') ? atof(ep) : 30000.0;
    if (!isfinite(v) || v < 0.0) v = 0.0;
    if (v > 1000000.0) v = 1000000.0;
    poll_us_cached = v;
  }
  if (poll_us_cached > 0.0) {
    const double t0 = now_us();
    for (;;) {
      uint64_t cur = 0;
      iree_status_t qst = iree_hal_semaphore_query(sem, &cur);
      if (!iree_status_is_ok(qst)) return qst;
      if (cur >= target_val) return iree_ok_status();
      if (now_us() - t0 >= poll_us_cached) break;
#if defined(_WIN32) && (defined(_M_X64) || defined(_M_IX86))
      _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
    }
  }
  return iree_hal_semaphore_wait(sem, target_val, iree_infinite_timeout(),
                                 IREE_ASYNC_WAIT_FLAG_NONE);
}

static int hrx_hal_fast_sync_io(void) {
  static int cached = -1;
  if (cached < 0) {
    const char* ef = getenv("STRATA_HRX_HAL_FAST_UPLOAD");
    cached = (ef && ef[0] != '\0') ? (atoi(ef) != 0 ? 1 : 0) : 1;
  }
  return cached;
}

static iree_status_t hrx_hal_sync_wait_sz(iree_hal_semaphore_t* sem, uint64_t val, size_t byte_size) {
  if (hrx_hal_fast_sync_io() && byte_size <= (1u << 20)) {
    return hrx_hal_sem_wait_hybrid(sem, val);
  }
  return iree_hal_semaphore_wait(sem, val, iree_infinite_timeout(),
                                 IREE_ASYNC_WAIT_FLAG_NONE);
}

static void write_err(char* err_buf, size_t err_cap, const char* msg) {
  if (!err_buf || err_cap == 0) return;
  snprintf(err_buf, err_cap, "%s", msg ? msg : "unknown error");
}

static iree_hal_command_buffer_mode_t hrx_hal_cmdbuf_mode_with_profile(
    iree_hal_command_buffer_mode_t base_mode) {
#if defined(STRATA_HRX_HAS_RETAIN_PROFILE_METADATA) && STRATA_HRX_HAS_RETAIN_PROFILE_METADATA
  const char* hrx_prof = getenv("HRX_PROFILE_MODE");
  const char* st_prof = getenv("STRATA_HRX_PROFILE");
  int active = 0;
  if (hrx_prof && hrx_prof[0] != '\0' && strcmp(hrx_prof, "0") != 0 &&
      strcmp(hrx_prof, "off") != 0 && strcmp(hrx_prof, "none") != 0) {
    active = 1;
  } else if (st_prof && st_prof[0] != '\0' && strcmp(st_prof, "0") != 0) {
    active = 1;
  }
  if (active) {
    base_mode = (iree_hal_command_buffer_mode_t)(
        base_mode | IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_PROFILE_METADATA);
  }
#endif
  return base_mode;
}

static int fail_status(iree_status_t st, const char* stage, char* err_buf,
                       size_t err_cap) {
  char buf[512];
  iree_host_size_t len = 0;
  iree_status_format(st, sizeof(buf), buf, &len);
  iree_status_ignore(st);
  if (err_buf && err_cap > 0) {
    snprintf(err_buf, err_cap, "%s: %.*s", stage, (int)len, buf);
  }
  return -1;
}

static int fail_loomc_result(const loomc_result_t* res, const char* stage,
                             char* err_buf, size_t err_cap) {
  if (res && loomc_result_diagnostic_count(res) > 0) {
    const loomc_diagnostic_t* d = loomc_result_diagnostic_at(res, 0);
    if (d && err_buf && err_cap > 0) {
      snprintf(err_buf, err_cap, "%s: %.*s: %.*s", stage, (int)d->code.size,
               d->code.data, (int)d->message.size, d->message.data);
      return -1;
    }
  }
  if (err_buf && err_cap > 0) {
    snprintf(err_buf, err_cap, "%s: loomc result failed", stage);
  }
  return -1;
}

typedef struct hrx_loom_cache_entry_t {
  char* path;
  uint8_t* bytes;
  size_t len;
} hrx_loom_cache_entry_t;

struct hrx_hal_runtime_t {
  iree_async_proactor_pool_t* proactor_pool;
  iree_async_frontier_tracker_t* frontier_tracker;
  iree_hal_device_group_t* device_group;
  iree_hal_pool_t* pool;
  iree_hal_pool_t* spill_pool;
  int spill_pool_failed;
  iree_hal_device_t* device;
  iree_hal_queue_t* dispatch_queue;
  iree_hal_queue_t* transfer_queue;
  int dispatch_queue_has_transfer;
  iree_hal_physical_device_affinity_t physical_affinity;
  loomc_target_environment_t* target_env;
  loomc_context_t* context;
  loomc_workspace_t* workspace;
  loomc_target_profile_t* profile;
  const iree_hal_executable_target_t* executable_target;
  loomc_compiler_t* compiler;
  loomc_pass_program_t* pipeline;
  // Pre-resolved kernel cache metadata (avoids repeated getenv/_stat64 per kernel).
  int kcache_enabled;
  int kcache_dir_ready;
  char kcache_dir[1024];
  char kcache_target_key[256];
  char kcache_ver_buf[256];
  // In-memory cache of .loom source files (owned until hrx_hal_runtime_destroy).
  hrx_loom_cache_entry_t* loom_cache;
  size_t loom_cache_count;
  size_t loom_cache_cap;
  // Reusable timeline semaphore for synchronous load-time uploads (single-threaded).
  iree_hal_semaphore_t* upload_sem;
  uint64_t upload_sem_val;
};

struct hrx_hal_kernel_t {
  iree_hal_executable_t* executable;
  iree_hal_executable_function_t function;
  uint32_t default_gx;
  uint32_t default_gy;
  uint32_t default_gz;
  uint8_t pad_gx_safe;  // 0=unsafe, 1=guarded in .loom [G], 2=extended (companion guard patch)
  uint32_t default_wg;  // verified workgroup_size.x from .loom source (0 if unknown)
};

struct hrx_hal_buffer_t {
  iree_hal_buffer_t* handle;
  size_t byte_size;
};

static const loomc_artifact_t* find_artifact_kind(const loomc_result_t* res,
                                                  loomc_artifact_kind_t kind) {
  for (size_t i = 0; i < loomc_result_artifact_count(res); ++i) {
    const loomc_artifact_t* a = loomc_result_artifact_at(res, i);
    if (a && a->kind == kind) return a;
  }
  return NULL;
}

static uint8_t* read_entire_file(const char* path, size_t* out_size) {
  *out_size = 0;
  FILE* f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (sz <= 0) {
    fclose(f);
    return NULL;
  }
  uint8_t* buf = (uint8_t*)malloc((size_t)sz);
  if (!buf) {
    fclose(f);
    return NULL;
  }
  size_t n = fread(buf, 1, (size_t)sz, f);
  fclose(f);
  if (n != (size_t)sz) {
    free(buf);
    return NULL;
  }
  *out_size = (size_t)sz;
  return buf;
}

static int loom_cache_get(hrx_hal_runtime_t* rt, const char* path,
                          const uint8_t** out_bytes, size_t* out_len) {
  *out_bytes = NULL;
  *out_len = 0;
  for (size_t i = 0; i < rt->loom_cache_count; ++i) {
    if (strcmp(rt->loom_cache[i].path, path) == 0) {
      *out_bytes = rt->loom_cache[i].bytes;
      *out_len = rt->loom_cache[i].len;
      return 0;
    }
  }
  size_t len = 0;
  uint8_t* bytes = read_entire_file(path, &len);
  if (!bytes) return -1;
  size_t plen = strlen(path);
  char* pcopy = (char*)malloc(plen + 1);
  if (!pcopy) {
    free(bytes);
    return -1;
  }
  memcpy(pcopy, path, plen + 1);
  if (rt->loom_cache_count == rt->loom_cache_cap) {
    size_t ncap = rt->loom_cache_cap ? rt->loom_cache_cap * 2 : 16;
    hrx_loom_cache_entry_t* ne = (hrx_loom_cache_entry_t*)realloc(
        rt->loom_cache, ncap * sizeof(*ne));
    if (!ne) {
      free(pcopy);
      free(bytes);
      return -1;
    }
    rt->loom_cache = ne;
    rt->loom_cache_cap = ncap;
  }
  rt->loom_cache[rt->loom_cache_count].path = pcopy;
  rt->loom_cache[rt->loom_cache_count].bytes = bytes;
  rt->loom_cache[rt->loom_cache_count].len = len;
  rt->loom_cache_count++;
  *out_bytes = bytes;
  *out_len = len;
  return 0;
}

int hrx_hal_runtime_create(const char* device_uri,
                           hrx_hal_runtime_t** out_rt,
                           char* err_buf, size_t err_cap) {
  *out_rt = NULL;
  hrx_hal_runtime_t* rt =
      (hrx_hal_runtime_t*)calloc(1, sizeof(hrx_hal_runtime_t));
  if (!rt) {
    write_err(err_buf, err_cap, "OOM allocating runtime");
    return -1;
  }

  iree_allocator_t alloc = iree_allocator_system();
  iree_status_t st =
      iree_hal_register_all_available_drivers(iree_hal_driver_registry_default());
  if (!iree_status_is_ok(st)) {
    hrx_hal_runtime_destroy(rt);
    return fail_status(st, "register_drivers", err_buf, err_cap);
  }

  st = iree_async_proactor_pool_create(
      iree_numa_node_count(), NULL, iree_async_proactor_pool_options_default(),
      alloc, &rt->proactor_pool);
  if (!iree_status_is_ok(st)) {
    hrx_hal_runtime_destroy(rt);
    return fail_status(st, "proactor_pool_create", err_buf, err_cap);
  }

  iree_hal_device_create_params_t params =
      iree_hal_device_create_params_default();
  params.proactor_pool = rt->proactor_pool;
  st = iree_hal_create_device(iree_hal_driver_registry_default(),
                              iree_make_cstring_view(device_uri), &params,
                              alloc, &rt->device);
  if (!iree_status_is_ok(st)) {
    hrx_hal_runtime_destroy(rt);
    return fail_status(st, "create_device", err_buf, err_cap);
  }

  st = iree_async_frontier_tracker_create(
      iree_async_frontier_tracker_options_default(), alloc,
      &rt->frontier_tracker);
  if (!iree_status_is_ok(st)) {
    hrx_hal_runtime_destroy(rt);
    return fail_status(st, "frontier_tracker_create", err_buf, err_cap);
  }

  st = iree_hal_device_group_create_from_device(
      rt->device, rt->frontier_tracker, alloc, &rt->device_group);
  if (!iree_status_is_ok(st)) {
    hrx_hal_runtime_destroy(rt);
    return fail_status(st, "device_group_create", err_buf, err_cap);
  }

  const iree_hal_device_queue_spec_t* queues =
      iree_hal_device_spec_queues(iree_hal_device_spec(rt->device));
  // Prefer a dedicated TRANSFER-only queue family (SDMA) when available so
  // staging H2D uploads can overlap with compute dispatches.
  iree_hal_queue_t* fallback_transfer = NULL;
  for (size_t i = 0; i < queues->family_count; ++i) {
    const iree_hal_queue_family_spec_t* fam = &queues->families[i];
    if (!fam->provisioned_queue_count) continue;
    if (!rt->dispatch_queue &&
        iree_all_bits_set(fam->role_flags,
                          IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH)) {
      rt->dispatch_queue = iree_hal_device_queue(rt->device, i, 0);
      rt->dispatch_queue_has_transfer =
          iree_all_bits_set(fam->role_flags,
                            IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER) ? 1 : 0;
      rt->physical_affinity = fam->physical_device_affinity;
    }
    if (iree_all_bits_set(fam->role_flags,
                          IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_TRANSFER)) {
      if (!iree_all_bits_set(fam->role_flags,
                             IREE_HAL_QUEUE_FAMILY_ROLE_FLAG_DISPATCH)) {
        if (!rt->transfer_queue) {
          rt->transfer_queue = iree_hal_device_queue(rt->device, i, 0);
        }
      } else if (!fallback_transfer) {
        size_t q_idx = 0;
        if (fam->provisioned_queue_count > 1) {
          const char* eq = getenv("STRATA_HRX_TRANSFER_Q_IDX");
          int v = eq ? atoi(eq) : 1;
          if (v >= 0 && (uint32_t)v < fam->provisioned_queue_count) q_idx = (size_t)v;
        }
        fallback_transfer = iree_hal_device_queue(rt->device, i, q_idx);
      }
    }
  }
  if (!rt->transfer_queue) rt->transfer_queue = fallback_transfer;
  if (getenv("STRATA_HRX_DEBUG_QUEUES")) {
    fprintf(stderr, "[HAL-QUEUES] family_count=%zu distinct_transfer=%d\n",
            queues->family_count,
            (rt->dispatch_queue != rt->transfer_queue) ? 1 : 0);
    for (size_t i = 0; i < queues->family_count; ++i) {
      const iree_hal_queue_family_spec_t* fam = &queues->families[i];
      fprintf(stderr, "  fam[%zu]: role=0x%x provisioned=%u\n",
              i, (unsigned)fam->role_flags, (unsigned)fam->provisioned_queue_count);
    }
  }
  if (!rt->dispatch_queue || !rt->transfer_queue) {
    hrx_hal_runtime_destroy(rt);
    write_err(err_buf, err_cap, "device missing dispatch or transfer queue");
    return -1;
  }

  iree_hal_pool_family_access_t accesses[2];
  memset(accesses, 0, sizeof(accesses));
  accesses[0].family = iree_hal_queue_family(rt->dispatch_queue);
  accesses[0].usage = IREE_HAL_BUFFER_USAGE_STORAGE;
  if (rt->dispatch_queue_has_transfer) {
    accesses[0].usage |= IREE_HAL_BUFFER_USAGE_TRANSFER;
  }
  iree_host_size_t access_count = 1;
  if (iree_hal_queue_family(rt->transfer_queue) == accesses[0].family) {
    accesses[0].usage |= IREE_HAL_BUFFER_USAGE_TRANSFER;
  } else {
    accesses[1].family = iree_hal_queue_family(rt->transfer_queue);
    accesses[1].usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
    access_count = 2;
  }
  iree_hal_pool_scope_t scope;
  memset(&scope, 0, sizeof(scope));
  scope.family_count = access_count;
  scope.families = accesses;
  iree_hal_slab_pool_options_t pool_opts;
  iree_hal_slab_pool_options_initialize(&pool_opts);
  pool_opts.trace_name = iree_make_cstring_view("strata.hrx_layer");
  st = iree_hal_slab_pool_create(rt->device_group, scope, &pool_opts, alloc,
                                 &rt->pool);
  if (!iree_status_is_ok(st)) {
    hrx_hal_runtime_destroy(rt);
    return fail_status(st, "slab_pool_create", err_buf, err_cap);
  }

  loomc_allocator_t lalloc = loomc_allocator_system();
  st = iree_status_from_loomc(
      loomc_target_environment_create_amdgpu(lalloc, &rt->target_env));
  if (!iree_status_is_ok(st)) {
    hrx_hal_runtime_destroy(rt);
    return fail_status(st, "target_env_create", err_buf, err_cap);
  }

  loomc_context_target_options_t ctx_tgt;
  memset(&ctx_tgt, 0, sizeof(ctx_tgt));
  ctx_tgt.type = LOOMC_STRUCTURE_TYPE_CONTEXT_TARGET_OPTIONS;
  ctx_tgt.structure_size = sizeof(ctx_tgt);
  ctx_tgt.target_environment = rt->target_env;

  loomc_context_options_t ctx_opts;
  memset(&ctx_opts, 0, sizeof(ctx_opts));
  ctx_opts.type = LOOMC_STRUCTURE_TYPE_CONTEXT_OPTIONS;
  ctx_opts.structure_size = sizeof(ctx_opts);
  ctx_opts.next = &ctx_tgt;

  st = iree_status_from_loomc(loomc_context_create(&ctx_opts, lalloc, &rt->context));
  if (!iree_status_is_ok(st)) {
    hrx_hal_runtime_destroy(rt);
    return fail_status(st, "loomc_context_create", err_buf, err_cap);
  }

  st = iree_status_from_loomc(
      loomc_workspace_create(NULL, lalloc, &rt->workspace));
  if (!iree_status_is_ok(st)) {
    hrx_hal_runtime_destroy(rt);
    return fail_status(st, "loomc_workspace_create", err_buf, err_cap);
  }

  loomc_amdgpu_iree_hal_target_options_t hal_tgt;
  memset(&hal_tgt, 0, sizeof(hal_tgt));
  hal_tgt.type = LOOMC_STRUCTURE_TYPE_AMDGPU_IREE_HAL_TARGET_OPTIONS;
  hal_tgt.structure_size = sizeof(hal_tgt);
  hal_tgt.device = rt->device;
  hal_tgt.physical_device_affinity = rt->physical_affinity;

  loomc_iree_hal_target_selection_t sel;
  memset(&sel, 0, sizeof(sel));
  loomc_result_t* res = NULL;
  st = iree_status_from_loomc(loomc_target_select_amdgpu_iree_hal(
      rt->target_env, &hal_tgt, lalloc, &sel, &res));
  if (!iree_status_is_ok(st)) {
    loomc_result_release(res);
    hrx_hal_runtime_destroy(rt);
    return fail_status(st, "select_amdgpu_iree_hal", err_buf, err_cap);
  }
  if (!res || !loomc_result_succeeded(res)) {
    int rc = fail_loomc_result(res, "select_amdgpu_iree_hal", err_buf, err_cap);
    loomc_result_release(res);
    hrx_hal_runtime_destroy(rt);
    return rc;
  }
  rt->profile = sel.target_profile;
  rt->executable_target = sel.executable_target;
  loomc_result_release(res);

  st = iree_status_from_loomc(
      loomc_compiler_create(rt->context, NULL, lalloc, &rt->compiler));
  if (!iree_status_is_ok(st)) {
    hrx_hal_runtime_destroy(rt);
    return fail_status(st, "compiler_create", err_buf, err_cap);
  }

  loomc_target_pipeline_options_t pipe_opts;
  memset(&pipe_opts, 0, sizeof(pipe_opts));
  pipe_opts.type = LOOMC_STRUCTURE_TYPE_TARGET_PIPELINE_OPTIONS;
  pipe_opts.structure_size = sizeof(pipe_opts);
  pipe_opts.identifier = loomc_make_cstring_view("strata-hrx-prepared-low");
  pipe_opts.kind = LOOMC_TARGET_PIPELINE_KIND_PREPARED_LOW;
  pipe_opts.control_flow_lowering = LOOMC_TARGET_CONTROL_FLOW_LOWERING_CFG;
  pipe_opts.source_to_low_max_errors = 20;

  res = NULL;
  st = iree_status_from_loomc(loomc_pass_program_create_from_target_pipeline(
      rt->context, &pipe_opts, lalloc, &rt->pipeline, &res));
  if (!iree_status_is_ok(st) || !res || !loomc_result_succeeded(res)) {
    int rc = !iree_status_is_ok(st)
                 ? fail_status(st, "pipeline_create", err_buf, err_cap)
                 : fail_loomc_result(res, "pipeline_create", err_buf, err_cap);
    loomc_result_release(res);
    hrx_hal_runtime_destroy(rt);
    return rc;
  }
  loomc_result_release(res);

  hrx_hal_runtime_target_key(rt, rt->kcache_target_key, sizeof(rt->kcache_target_key));
  if (hrx_kcache_resolve_dir(rt->kcache_dir, sizeof(rt->kcache_dir))) {
    rt->kcache_enabled = 1;
    rt->kcache_dir_ready = 0;
#ifdef STRATA_HRX_VERSION
    const char* base_ver = STRATA_HRX_VERSION;
#else
    const char* base_ver = "0.3.1";
#endif
#ifdef STRATA_HRX_LOOMC_PATH
    const char* loomc_lib_path = STRATA_HRX_LOOMC_PATH;
#else
    const char* loomc_lib_path = "";
#endif
#ifdef STRATA_HRX_IREE_PATH
    const char* iree_lib_path = STRATA_HRX_IREE_PATH;
#else
    const char* iree_lib_path = "";
#endif
    char loomc_resolved[1100], iree_resolved[1100];
    const char* loomc_fp_path = loomc_lib_path;
    const char* iree_fp_path = iree_lib_path;
    if ((loomc_lib_path[0] && !strchr(loomc_lib_path, '/') && !strchr(loomc_lib_path, '\\')) ||
        (iree_lib_path[0] && !strchr(iree_lib_path, '/') && !strchr(iree_lib_path, '\\'))) {
      char exe_dir[1024] = {0};
#ifdef _WIN32
      DWORD n = GetModuleFileNameA(NULL, exe_dir, (DWORD)sizeof(exe_dir));
      if (n > 0 && n < sizeof(exe_dir)) {
        char* sl1 = strrchr(exe_dir, '\\');
        char* sl2 = strrchr(exe_dir, '/');
        char* sl = (sl1 && sl2) ? (sl1 > sl2 ? sl1 : sl2) : (sl1 ? sl1 : sl2);
        if (sl) *sl = '\0';
        else exe_dir[0] = '\0';
      } else {
        exe_dir[0] = '\0';
      }
#else
      ssize_t n = readlink("/proc/self/exe", exe_dir, sizeof(exe_dir) - 1);
      if (n > 0) {
        exe_dir[n] = '\0';
        char* sl = strrchr(exe_dir, '/');
        if (sl) *sl = '\0';
        else exe_dir[0] = '\0';
      } else {
        exe_dir[0] = '\0';
      }
#endif
      if (exe_dir[0]) {
        if (loomc_lib_path[0] && !strchr(loomc_lib_path, '/') && !strchr(loomc_lib_path, '\\')) {
          if (snprintf(loomc_resolved, sizeof(loomc_resolved), "%s/%s", exe_dir, loomc_lib_path) < (int)sizeof(loomc_resolved))
            loomc_fp_path = loomc_resolved;
        }
        if (iree_lib_path[0] && !strchr(iree_lib_path, '/') && !strchr(iree_lib_path, '\\')) {
          if (snprintf(iree_resolved, sizeof(iree_resolved), "%s/%s", exe_dir, iree_lib_path) < (int)sizeof(iree_resolved))
            iree_fp_path = iree_resolved;
        }
      }
    }
    char loomc_fp[64], iree_fp[64];
    hrx_kcache_file_fingerprint(loomc_fp_path, loomc_fp, sizeof(loomc_fp));
    hrx_kcache_file_fingerprint(iree_fp_path, iree_fp, sizeof(iree_fp));
    snprintf(rt->kcache_ver_buf, sizeof(rt->kcache_ver_buf),
             "%s|kcache-v2|prepared-low|loomc=%s|iree=%s",
             base_ver, loomc_fp, iree_fp);
    (void)hrx_kcache_cleanup_stale_tmp(rt->kcache_dir);
    uint64_t max_mb = HRX_KCACHE_DEFAULT_MAX_MB;
    const char* env_max = getenv("STRATA_HRX_KCACHE_MAX_MB");
    if (env_max && env_max[0] != '\0') {
      char* endp = NULL;
      unsigned long long v = strtoull(env_max, &endp, 10);
      if (endp && *endp == '\0') max_mb = (uint64_t)v;
    }
    if (max_mb > 0) {
      if (max_mb > (UINT64_MAX >> 20)) max_mb = (UINT64_MAX >> 20);
      (void)hrx_kcache_prune_dir(rt->kcache_dir, max_mb * 1024ULL * 1024ULL);
    }
  }

  *out_rt = rt;
  return 0;
}

void hrx_hal_runtime_destroy(hrx_hal_runtime_t* rt) {
  if (!rt) return;
  for (size_t i = 0; i < rt->loom_cache_count; ++i) {
    free(rt->loom_cache[i].path);
    free(rt->loom_cache[i].bytes);
  }
  free(rt->loom_cache);
  iree_hal_semaphore_release(rt->upload_sem);
  loomc_pass_program_release(rt->pipeline);
  loomc_compiler_release(rt->compiler);
  loomc_target_profile_release(rt->profile);
  loomc_workspace_release(rt->workspace);
  loomc_context_release(rt->context);
  loomc_target_environment_release(rt->target_env);
  iree_hal_pool_release(rt->spill_pool);
  iree_hal_pool_release(rt->pool);
  iree_hal_device_group_release(rt->device_group);
  iree_hal_device_release(rt->device);
  iree_async_frontier_tracker_release(rt->frontier_tracker);
  iree_async_proactor_pool_release(rt->proactor_pool);
  free(rt);
}

void hrx_hal_runtime_target_key(const hrx_hal_runtime_t* rt, char* out_buf, size_t out_cap) {
  if (!out_buf || out_cap == 0) return;
  out_buf[0] = '\0';
  if (!rt || !rt->executable_target) return;
  iree_string_view_t tk = rt->executable_target->target_key;
  if (!tk.data || tk.size == 0) return;
  size_t n = tk.size < (out_cap - 1) ? tk.size : (out_cap - 1);
  memcpy(out_buf, tk.data, n);
  out_buf[n] = '\0';
}

int hrx_hal_runtime_is_gfx12(const hrx_hal_runtime_t* rt) {
  char key[256];
  hrx_hal_runtime_target_key(rt, key, sizeof(key));
  return (strstr(key, "gfx12") != NULL) ? 1 : 0;
}

// STRATA_HRX_INST_PREFETCH: upper limit in 128-byte units (default 255 = whole kernel up to 32 KiB, 0 = off). gfx12 only.
static unsigned inst_prefetch_limit(const hrx_hal_runtime_t* rt) {
  if (!hrx_hal_runtime_is_gfx12(rt)) return 0;
  const char* e = getenv("STRATA_HRX_INST_PREFETCH");
  if (!e || !*e) return 255;
  int v = atoi(e);
  return v < 0 ? 0 : (v > 255 ? 255 : (unsigned)v);
}

// Exact allowlist for gfx1201 grid-size dispatch stall workaround (ROCm#6689 / TheRock#8634).
// tier=1: verified row/wrow < rows boundary guard in current .loom files (conservative mode).
// tier=2: companion guard patch targets in moe_experts_dp4a.loom, moe_experts_q8_gfx12.loom,
//         and qwen4_layer_ops_fast.loom (extended mode).
static uint8_t hrx_hal_classify_pad_gx_safe(const char* kernel_symbol, uint32_t* out_wg) {
  if (out_wg) *out_wg = 0;
  if (!kernel_symbol || kernel_symbol[0] == '\0') return 0;
  const char* s = (kernel_symbol[0] == '@') ? (kernel_symbol + 1) : kernel_symbol;
  if (s[0] == '\0') return 0;

  // Hard exclusions: orig_gx-dependent reductions, last-CTA counters, or unguarded kernels.
  if (strstr(s, "argmax") != NULL ||
      strstr(s, "_res_prenorm_q8_1") != NULL ||
      strstr(s, "_mwg") != NULL ||
      strcmp(s, "quantize_f32_to_q8_1") == 0 ||
      strcmp(s, "quantize_f32_to_q8_1_t4") == 0 ||
      strcmp(s, "gemv_iq3_s_dp4a_pipe2") == 0) {
    return 0;
  }

  typedef struct {
    const char* name;
    uint8_t tier;
    uint16_t wg;
  } hrx_pad_entry_t;

  static const hrx_pad_entry_t kPadAllow[] = {
      // dense_gemvs_{dp4a,t4}.loom & dense_decode_gemv.loom (guarded, wg=256)
      {"gemv_q8_0_dp4a", 1, 256},
      {"gemv_q8_0_f32_direct", 1, 256},
      {"gemv_q8_0_dp4a_t4", 1, 256},
      {"gemv_q6_k_dp4a", 1, 256},
      {"gemv_q6_k_dp4a_t4", 1, 256},
      {"gemv_q4_k_dp4a", 1, 256},
      {"gemv_q4_k_dp4a_t4", 1, 256},
      {"gemv_q4_k_dp4a_pipe", 1, 256},
      {"gemv_q4_k_dp4a_2row", 1, 256},
      {"gemv_q5_k_dp4a", 1, 256},
      {"gemv_q5_k_dp4a_t4", 1, 256},
      {"gemv_f32_vec4", 1, 256},
      {"gemv_f32_vec4_t4", 1, 256},
      {"gemv_bf16_vec4", 1, 256},
      {"gemv_bf16_vec4_t4", 1, 256},
      {"gemv_f16_vec4", 1, 256},
      {"gemv_f16_vec4_t4", 1, 256},
      // dense_moe_fast_gfx12.loom 2-row GEMVs (@dm.wg=256 in host config)
      {"gemv_q4_k_dp4a_2row_gfx12", 1, 256},
      {"gemv_q5_k_dp4a_2row_gfx12", 1, 256},
      {"gemv_q6_k_dp4a_2row_gfx12", 1, 256},
      {"gemv_q8_0_dp4a_2row_gfx12", 1, 256},
      {"gemv_q5_0_dp4a_2row_gfx12", 1, 256},
      {"gemv_iq4_xs_dp4a_2row_gfx12", 1, 256},
      // dense_decode_gemv.loom & dense_iq2xxs_fast_gfx12.loom (guarded, wg=256)
      {"gemv_iq3_s_dp4a_2row_pipe", 1, 256},
      {"gemv_iq3_xxs_dp4a_2row_x2", 1, 256},
      {"gemv_iq2_xxs_dp4a_2row_gfx12", 1, 256},
      {"gemv_iq2_xxs_dp4a_4row_gfx12", 1, 256},
      // dense_moe_fast_gfx12.loom & dense_moe_ops.loom (guarded, hardcoded wg=128)
      // Note: *_res_prenorm_q8_1 excluded above because cta_ctr depends on orig_gx.
      {"dm_moe_proj_f16", 1, 128},
      {"dm_moe_proj_f32", 1, 128},
      {"dm_moe_proj_iq2_s", 1, 128},
      {"dm_moe_proj_iq2_xs", 1, 128},
      {"dm_moe_proj_iq2_xxs", 1, 128},
      {"dm_moe_proj_iq3_s", 1, 128},
      {"dm_moe_proj_iq3_xxs", 1, 128},
      {"dm_moe_proj_iq4_xs", 1, 128},
      {"dm_moe_proj_mxfp4", 1, 128},
      {"dm_moe_proj_q4_0", 1, 128},
      {"dm_moe_proj_q4_k", 1, 128},
      {"dm_moe_proj_q6_k", 1, 128},
      {"dm_moe_proj_q8_0", 1, 128},
      {"dm_moe_down_combine_f16", 1, 128},
      {"dm_moe_down_combine_f32", 1, 128},
      {"dm_moe_down_combine_iq2_s", 1, 128},
      {"dm_moe_down_combine_iq2_xs", 1, 128},
      {"dm_moe_down_combine_iq2_xxs", 1, 128},
      {"dm_moe_down_combine_iq3_s", 1, 128},
      {"dm_moe_down_combine_iq3_xxs", 1, 128},
      {"dm_moe_down_combine_iq4_xs", 1, 128},
      {"dm_moe_down_combine_mxfp4", 1, 128},
      {"dm_moe_down_combine_mxfp4_bias", 1, 128},
      {"dm_moe_down_combine_q4_0", 1, 128},
      {"dm_moe_down_combine_q4_k", 1, 128},
      {"dm_moe_down_combine_q6_k", 1, 128},
      {"dm_moe_down_combine_q8_0", 1, 128},
      // moe_experts_kquant.loom & mtp_q4k_moe.loom (guarded, wg=256; hyb_cnt atomic gated on bx==0)
      {"fused_moe_gu_swiglu_iq4_xs_dp4a", 1, 256},
      {"fused_moe_down_combine_addsh_iq4_xs_dp4a", 1, 256},
      {"fused_moe_gu_swiglu_q4_k_dp4a", 1, 256},
      {"fused_moe_gu_swiglu_q4_k_dp4a_v2", 1, 256},
      {"fused_moe_down_combine_addsh_q4_k_dp4a", 1, 256},
      {"fused_moe_gu_swiglu_q5_k_dp4a", 1, 256},
      {"fused_moe_down_combine_addsh_q5_k_dp4a", 1, 256},
      {"fused_moe_gu_swiglu_iq4_xs_dp4a_t4", 1, 256},
      {"fused_moe_down_combine_addsh_iq4_xs_dp4a_t4", 1, 256},
      {"fused_moe_gu_swiglu_q4_k_dp4a_t4", 1, 256},
      {"fused_moe_down_combine_addsh_q4_k_dp4a_t4", 1, 256},
      {"fused_moe_gu_swiglu_q5_k_dp4a_t4", 1, 256},
      {"fused_moe_down_combine_addsh_q5_k_dp4a_t4", 1, 256},
      {"fused_moe_gu_swiglu_iq4_xs_dp4a_hyb", 1, 256},
      {"fused_moe_down_combine_addsh_iq4_xs_dp4a_hyb", 1, 256},
      {"fused_moe_gu_swiglu_q4_k_dp4a_hyb", 1, 256},
      {"fused_moe_down_combine_addsh_q4_k_dp4a_hyb", 1, 256},
      {"fused_moe_gu_swiglu_q5_k_dp4a_hyb", 1, 256},
      {"fused_moe_down_combine_addsh_q5_k_dp4a_hyb", 1, 256},
      {"fused_moe_gu_swiglu_iq4_xs_dp4a_hyb_cnt", 1, 256},
      {"fused_moe_gu_swiglu_q4_k_dp4a_hyb_cnt", 1, 256},
      {"fused_moe_gu_swiglu_q5_k_dp4a_hyb_cnt", 1, 256},
      {"fused_moe_gu_swiglu_iq4_xs_dp4a_t4_hyb_cnt", 1, 256},
      {"fused_moe_down_combine_addsh_iq4_xs_dp4a_t4_hyb", 1, 256},
      {"fused_moe_gu_swiglu_q4_k_dp4a_t4_hyb_cnt", 1, 256},
      {"fused_moe_down_combine_addsh_q4_k_dp4a_t4_hyb", 1, 256},
      {"fused_moe_gu_swiglu_q5_k_dp4a_t4_hyb_cnt", 1, 256},
      {"fused_moe_down_combine_addsh_q5_k_dp4a_t4_hyb", 1, 256},
      // fused_shared_down_* (guarded, wg=256; dense_gemvs.loom fused_shared_down_add_q8 excluded)
      {"fused_shared_down_add_q8_dp4a", 1, 256},
      {"fused_shared_down_q8_f32_out", 1, 256},
      {"fused_shared_down_add_q8_f32_direct", 1, 256},
      {"fused_shared_down_q8_f32_out_t4", 1, 256},
      {"fused_shared_down_iq3_xxs_f32_out", 1, 256},
      {"fused_shared_down_iq3_xxs_f32_out_t4", 1, 256},
      {"fused_shared_down_q5_k_f32_out", 1, 256},
      {"fused_shared_down_q4_k_f32_out", 1, 256},
      {"fused_shared_down_q5_k_f32_out_t4", 1, 256},
      {"fused_shared_down_q4_k_f32_out_t4", 1, 256},
      // tier=2: moe_experts_dp4a.loom (@md.wg=256, companion guard patch)
      {"fused_moe_gu_swiglu_iq3_s_dp4a", 2, 256},
      {"fused_moe_gu_swiglu_iq2_s_dp4a", 2, 256},
      {"fused_moe_gu_swiglu_iq2_xs_dp4a", 2, 256},
      {"fused_moe_gu_swiglu_iq2_xxs_dp4a", 2, 256},
      {"fused_moe_gu_swiglu_iq3_xxs_dp4a", 2, 256},
      {"fused_moe_gu_swiglu_iq1_s_dp4a", 2, 256},
      {"fused_moe_gu_swiglu_iq1_m_dp4a", 2, 256},
      {"fused_moe_down_combine_addsh_iq3_s_dp4a", 2, 256},
      {"fused_moe_down_combine_addsh_iq2_s_dp4a", 2, 256},
      {"fused_moe_down_combine_addsh_iq2_xs_dp4a", 2, 256},
      {"fused_moe_down_combine_addsh_iq2_xxs_dp4a", 2, 256},
      {"fused_moe_down_combine_addsh_iq3_xxs_dp4a", 2, 256},
      {"fused_moe_down_combine_addsh_iq1_s_dp4a", 2, 256},
      {"fused_moe_down_combine_addsh_iq1_m_dp4a", 2, 256},
      // tier=2: moe_experts_q8_gfx12.loom (hardcoded wg=1024, companion guard patch)
      {"fused_moe_gu_swiglu_iq2_xs_dp4a_q8_1", 2, 1024},
      {"fused_moe_gu_swiglu_iq2_s_dp4a_q8_1", 2, 1024},
      // tier=2: qwen4_layer_ops_fast.loom (hardcoded wg=1024, companion guard patch)
      {"fused_hc_up_mix_q8_1_f32", 2, 1024},
      {"fused_hc_up_mix_q6k_q8_1_f32", 2, 1024},
  };

  for (size_t i = 0; i < sizeof(kPadAllow) / sizeof(kPadAllow[0]); ++i) {
    if (strcmp(s, kPadAllow[i].name) == 0) {
      if (out_wg) *out_wg = (uint32_t)kPadAllow[i].wg;
      return kPadAllow[i].tier;
    }
  }
  return 0;
}

int hrx_hal_kernel_jit(hrx_hal_runtime_t* rt, const char* loom_path,
                       const char* config_text, const char* kernel_symbol,
                       hrx_hal_kernel_t** out_kernel, double* out_parse_ms,
                       double* out_compile_ms, double* out_load_ms,
                       size_t* out_hsaco_bytes, char* err_buf, size_t err_cap) {
  if (!out_kernel) {
    write_err(err_buf, err_cap, "hrx_hal_kernel_jit: out_kernel is NULL");
    return -1;
  }
  *out_kernel = NULL;
  if (!rt || !loom_path || !kernel_symbol) {
    write_err(err_buf, err_cap, "hrx_hal_kernel_jit: NULL argument");
    return -1;
  }
  size_t src_len = 0;
  const uint8_t* src_bytes = NULL;
  if (loom_cache_get(rt, loom_path, &src_bytes, &src_len) != 0 || !src_bytes) {
    if (err_buf && err_cap > 0) {
      snprintf(err_buf, err_cap, "failed to read loom source: %s", loom_path);
    }
    return -1;
  }

  char cache_path[1088];
  int cache_enabled = rt->kcache_enabled;
  if (cache_enabled) {
    char key_hex[33];
    hrx_kcache_make_key(rt->kcache_ver_buf, rt->kcache_target_key,
                        kernel_symbol, config_text,
                        src_bytes, src_len, key_hex, sizeof(key_hex));
    if (hrx_kcache_build_path(rt->kcache_dir, key_hex, cache_path, sizeof(cache_path)) != 0) {
      cache_enabled = 0;
    }
  }

  if (cache_enabled) {
    uint32_t cgx = 1, cgy = 1, cgz = 1;
    uint8_t* cached_hsaco = NULL;
    size_t cached_len = 0;
    if (hrx_kcache_read(cache_path, &cgx, &cgy, &cgz, &cached_hsaco, &cached_len) == 0) {
      double tc0 = now_us();
      iree_hal_executable_t* cexec = NULL;
      iree_hal_executable_load_params_t clp;
      iree_hal_executable_load_params_initialize(&clp);
      (void)hrx_hsaco_set_inst_prefetch(cached_hsaco, cached_len, inst_prefetch_limit(rt));
      clp.executable_data = iree_make_const_byte_span(cached_hsaco, cached_len);
      iree_status_t cst = iree_hal_executable_load(
          iree_hal_queue_family(rt->dispatch_queue), rt->executable_target, &clp, &cexec);
      free(cached_hsaco);
      if (iree_status_is_ok(cst) && cexec) {
        iree_hal_executable_function_t cfn;
        cst = iree_hal_executable_lookup_function_by_name(
            cexec, iree_make_cstring_view(kernel_symbol), &cfn);
        if (iree_status_is_ok(cst)) {
          double tc1 = now_us();
          hrx_hal_kernel_t* ck = (hrx_hal_kernel_t*)calloc(1, sizeof(hrx_hal_kernel_t));
          if (ck) {
            uint32_t dwg = 0;
            ck->executable = cexec;
            ck->function = cfn;
            ck->default_gx = cgx;
            ck->default_gy = cgy;
            ck->default_gz = cgz;
            ck->pad_gx_safe = hrx_hal_classify_pad_gx_safe(kernel_symbol, &dwg);
            ck->default_wg = dwg;
            if (out_parse_ms) *out_parse_ms = 0.0;
            if (out_compile_ms) *out_compile_ms = 0.0;
            if (out_load_ms) *out_load_ms = (tc1 - tc0) / 1000.0;
            if (out_hsaco_bytes) *out_hsaco_bytes = cached_len;
            *out_kernel = ck;
            return 0;
          }
        }
        iree_hal_executable_release(cexec);
      }
      iree_status_ignore(cst);
    }
  }

  loomc_allocator_t lalloc = loomc_allocator_system();
  loomc_source_t* src = NULL;
  loomc_module_t* mod = NULL;
  loomc_source_t* cfg_src = NULL;
  loomc_module_t* cfg_mod = NULL;
  loomc_result_t* res = NULL;
  loomc_launch_config_program_t* launch_prog = NULL;
  iree_hal_executable_t* exec = NULL;
  loomc_target_specialization_t* specs = NULL;
  int rc = -1;

  loomc_source_options_t src_opts;
  memset(&src_opts, 0, sizeof(src_opts));
  src_opts.type = LOOMC_STRUCTURE_TYPE_SOURCE_OPTIONS;
  src_opts.structure_size = sizeof(src_opts);
  src_opts.format = LOOMC_SOURCE_FORMAT_TEXT;
  src_opts.identifier = loomc_make_cstring_view(loom_path);
  src_opts.contents = loomc_make_byte_span(src_bytes, src_len);
  src_opts.storage = LOOMC_SOURCE_STORAGE_BORROWED;

  iree_status_t st =
      iree_status_from_loomc(loomc_source_create(&src_opts, lalloc, &src));
  if (!iree_status_is_ok(st)) {
    rc = fail_status(st, "source_create", err_buf, err_cap);
    goto done;
  }

  double t0 = now_us();
  st = iree_status_from_loomc(loomc_module_deserialize_from_source(
      rt->context, rt->workspace, src, NULL, lalloc, &mod, &res));
  double t1 = now_us();
  if (out_parse_ms) *out_parse_ms = (t1 - t0) / 1000.0;
  if (!iree_status_is_ok(st) || !res || !loomc_result_succeeded(res)) {
    rc = !iree_status_is_ok(st)
             ? fail_status(st, "parse", err_buf, err_cap)
             : fail_loomc_result(res, "parse", err_buf, err_cap);
    goto done;
  }
  loomc_result_release(res);
  res = NULL;

  if (config_text && config_text[0]) {
    loomc_source_options_t cfg_opts;
    memset(&cfg_opts, 0, sizeof(cfg_opts));
    cfg_opts.type = LOOMC_STRUCTURE_TYPE_SOURCE_OPTIONS;
    cfg_opts.structure_size = sizeof(cfg_opts);
    cfg_opts.format = LOOMC_SOURCE_FORMAT_TEXT;
    cfg_opts.identifier = loomc_make_cstring_view("config.loom");
    cfg_opts.contents = loomc_make_byte_span(config_text, strlen(config_text));
    cfg_opts.storage = LOOMC_SOURCE_STORAGE_BORROWED;
    st = iree_status_from_loomc(loomc_source_create(&cfg_opts, lalloc, &cfg_src));
    if (!iree_status_is_ok(st)) {
      rc = fail_status(st, "cfg_source_create", err_buf, err_cap);
      goto done;
    }
    st = iree_status_from_loomc(loomc_module_deserialize_text_from_source(
        rt->context, rt->workspace, cfg_src, NULL, lalloc, &cfg_mod, &res));
    if (!iree_status_is_ok(st) || !res || !loomc_result_succeeded(res)) {
      rc = !iree_status_is_ok(st)
               ? fail_status(st, "cfg_parse", err_buf, err_cap)
               : fail_loomc_result(res, "cfg_parse", err_buf, err_cap);
      goto done;
    }
    loomc_result_release(res);
    res = NULL;
  }

  // Specialize ALL kernel.def symbols in the module to rt->profile so multi-kernel modules
  // with module-local targets (e.g. amdgpu.target<gfx12-generic>) never mix targets (AMDGPU/051).
  size_t spec_cap = 32;
  size_t spec_cnt = 0;
  specs = (loomc_target_specialization_t*)malloc(spec_cap * sizeof(loomc_target_specialization_t));
  if (!specs) {
    write_err(err_buf, err_cap, "OOM allocating target specializations");
    goto done;
  }
  const char* main_sym = (kernel_symbol && kernel_symbol[0] == '@') ? (kernel_symbol + 1) : kernel_symbol;
  specs[spec_cnt].function_symbol = loomc_make_cstring_view(main_sym);
  specs[spec_cnt].target_profile = rt->profile;
  spec_cnt++;
  {
    const char* p = (const char*)src_bytes;
    const char* end = p + src_len;
    const size_t kw_len = 10; // strlen("kernel.def")
    int line_start = 1;
    while (p < end) {
      if (line_start) {
        const char* ws = p;
        while (ws < end && (*ws == ' ' || *ws == '\t')) ws++;
        if (ws + 1 < end && ws[0] == '/' && ws[1] == '/') {
          while (p < end && *p != '\n') p++;
          if (p < end) p++;
          line_start = 1;
          continue;
        }
        line_start = 0;
      }
      if (*p == '\n') {
        p++;
        line_start = 1;
        continue;
      }
      if ((size_t)(end - p) > kw_len && memcmp(p, "kernel.def", kw_len) == 0 &&
          (p == (const char*)src_bytes || !(isalnum((unsigned char)p[-1]) || p[-1] == '_' || p[-1] == '.')) &&
          (p[kw_len] == ' ' || p[kw_len] == '\t')) {
        const char* q = p + kw_len;
        while (q < end && (*q == ' ' || *q == '\t')) q++;
        // Skip optional attribute clauses like target(@rdna4_w64) before the kernel @symbol.
        while (q < end && *q != '@' && *q != '\n') {
          if (*q == '(') {
            int depth = 1;
            q++;
            while (q < end && depth > 0) {
              if (*q == '(') depth++;
              else if (*q == ')') depth--;
              q++;
            }
          } else {
            q++;
          }
        }
        if (q < end && *q == '@') {
          const char* s0 = q + 1;
          const char* s1 = s0;
          while (s1 < end && (isalnum((unsigned char)*s1) || *s1 == '_' || *s1 == '.')) s1++;
          size_t slen = (size_t)(s1 - s0);
          if (slen > 0) {
            int dup = 0;
            for (size_t i = 0; i < spec_cnt; ++i) {
              if (specs[i].function_symbol.size == slen &&
                  memcmp(specs[i].function_symbol.data, s0, slen) == 0) {
                dup = 1;
                break;
              }
            }
            if (!dup) {
              if (spec_cnt == spec_cap) {
                size_t ncap = spec_cap * 2;
                loomc_target_specialization_t* ns =
                    (loomc_target_specialization_t*)realloc(specs, ncap * sizeof(loomc_target_specialization_t));
                if (!ns) {
                  write_err(err_buf, err_cap, "OOM growing target specializations");
                  goto done;
                }
                specs = ns;
                spec_cap = ncap;
              }
              specs[spec_cnt].function_symbol.data = s0;
              specs[spec_cnt].function_symbol.size = slen;
              specs[spec_cnt].target_profile = rt->profile;
              spec_cnt++;
            }
          }
        }
        p = q;
        continue;
      }
      p++;
    }
  }

  loomc_target_specialization_options_t spec_opts;
  memset(&spec_opts, 0, sizeof(spec_opts));
  spec_opts.type = LOOMC_STRUCTURE_TYPE_TARGET_SPECIALIZATION_OPTIONS;
  spec_opts.structure_size = sizeof(spec_opts);
  spec_opts.specializations = specs;
  spec_opts.specialization_count = spec_cnt;

  loomc_compile_options_t comp_opts;
  memset(&comp_opts, 0, sizeof(comp_opts));
  comp_opts.type = LOOMC_STRUCTURE_TYPE_COMPILE_OPTIONS;
  comp_opts.structure_size = sizeof(comp_opts);
  comp_opts.next = &spec_opts;
  comp_opts.module_name = loomc_make_cstring_view(kernel_symbol);
  comp_opts.artifact_flags = LOOMC_COMPILE_ARTIFACT_FLAG_LAUNCH_CONFIG;
  comp_opts.config_module = cfg_mod;

  double t2 = now_us();
  st = iree_status_from_loomc(loomc_compile_module(
      rt->compiler, rt->workspace, rt->pipeline, mod, &comp_opts, lalloc, &res));
  double t3 = now_us();
  if (out_compile_ms) *out_compile_ms = (t3 - t2) / 1000.0;
  if (!iree_status_is_ok(st) || !res || !loomc_result_succeeded(res)) {
    rc = !iree_status_is_ok(st)
             ? fail_status(st, "compile", err_buf, err_cap)
             : fail_loomc_result(res, "compile", err_buf, err_cap);
    goto done;
  }

  const loomc_artifact_t* launch_art =
      find_artifact_kind(res, LOOMC_ARTIFACT_KIND_LAUNCH_CONFIG);
  uint32_t gx = 1, gy = 1, gz = 1;
  if (launch_art) {
    st = iree_status_from_loomc(
        loomc_launch_config_program_load(launch_art, lalloc, &launch_prog));
    if (!iree_status_is_ok(st) || !launch_prog) {
      rc = !iree_status_is_ok(st)
               ? fail_status(st, "launch_config_load", err_buf, err_cap)
               : (write_err(err_buf, err_cap, "launch_config_load returned NULL"), -1);
      goto done;
    }
    loomc_launch_config_function_t lfn =
        loomc_launch_config_function_invalid();
    st = iree_status_from_loomc(loomc_launch_config_program_lookup_function(
        launch_prog, loomc_make_cstring_view(kernel_symbol), &lfn));
    if (!iree_status_is_ok(st)) {
      rc = fail_status(st, "launch_config_lookup", err_buf, err_cap);
      goto done;
    }
    loomc_launch_config_t lc;
    memset(&lc, 0, sizeof(lc));
    st = iree_status_from_loomc(
        loomc_launch_config_program_invoke(launch_prog, lfn, NULL, 0, &lc));
    if (!iree_status_is_ok(st)) {
      rc = fail_status(st, "launch_config_invoke", err_buf, err_cap);
      goto done;
    }
    gx = lc.workgroup_count.x;
    gy = lc.workgroup_count.y;
    gz = lc.workgroup_count.z;
  }
  loomc_result_release(res);
  res = NULL;

  loomc_emit_options_t emit_opts;
  memset(&emit_opts, 0, sizeof(emit_opts));
  emit_opts.type = LOOMC_STRUCTURE_TYPE_EMIT_OPTIONS;
  emit_opts.structure_size = sizeof(emit_opts);
  emit_opts.artifact_format =
      loomc_make_cstring_view(LOOMC_ARTIFACT_FORMAT_AMDGPU_HSACO);
  emit_opts.artifact_flags = LOOMC_EMIT_ARTIFACT_FLAG_PRIMARY;

  double t4 = now_us();
  st = iree_status_from_loomc(
      loomc_emit_module(rt->target_env, rt->workspace, mod, &emit_opts, lalloc, &res));
  if (!iree_status_is_ok(st) || !res || !loomc_result_succeeded(res)) {
    rc = !iree_status_is_ok(st)
             ? fail_status(st, "emit", err_buf, err_cap)
             : fail_loomc_result(res, "emit", err_buf, err_cap);
    goto done;
  }

  const loomc_artifact_t* hsaco =
      find_artifact_kind(res, LOOMC_ARTIFACT_KIND_EXECUTABLE);
  if (!hsaco) {
    write_err(err_buf, err_cap, "HSACO artifact missing");
    goto done;
  }
  loomc_byte_span_t contents = loomc_byte_span_empty();
  st = iree_status_from_loomc(
      loomc_byte_sequence_clone(hsaco->contents, lalloc, &contents));
  if (!iree_status_is_ok(st)) {
    rc = fail_status(st, "clone_hsaco", err_buf, err_cap);
    goto done;
  }
  if (out_hsaco_bytes) *out_hsaco_bytes = contents.data_length;

  // Loaded from a copy: the kernel cache below keeps the compiler's own output.
  uint8_t* image = (uint8_t*)malloc(contents.data_length);
  if (image) {
    memcpy(image, contents.data, contents.data_length);
    (void)hrx_hsaco_set_inst_prefetch(image, contents.data_length, inst_prefetch_limit(rt));
  }

  iree_hal_executable_load_params_t load_params;
  iree_hal_executable_load_params_initialize(&load_params);
  load_params.executable_data =
      iree_make_const_byte_span(image ? image : contents.data, contents.data_length);
  st = iree_hal_executable_load(iree_hal_queue_family(rt->dispatch_queue),
                                rt->executable_target, &load_params, &exec);
  free(image);
  if (!iree_status_is_ok(st)) {
    loomc_allocator_free(lalloc, (void*)contents.data);
    rc = fail_status(st, "hal_executable_load", err_buf, err_cap);
    goto done;
  }

  iree_hal_executable_function_t fn;
  st = iree_hal_executable_lookup_function_by_name(
      exec, iree_make_cstring_view(kernel_symbol), &fn);
  if (iree_status_is_ok(st) && cache_enabled) {
    if (!rt->kcache_dir_ready) {
      if (hrx_kcache_mkdir_p(rt->kcache_dir) == 0) {
        rt->kcache_dir_ready = 1;
      }
    }
    if (rt->kcache_dir_ready) {
      errno = 0;
      if (hrx_kcache_write_atomic_no_mkdir(cache_path, gx, gy, gz,
                                           (const uint8_t*)contents.data,
                                           contents.data_length) != 0 &&
          errno == ENOENT) {
        rt->kcache_dir_ready = 0;
        if (hrx_kcache_mkdir_p(rt->kcache_dir) == 0) {
          rt->kcache_dir_ready = 1;
          (void)hrx_kcache_write_atomic_no_mkdir(cache_path, gx, gy, gz,
                                                 (const uint8_t*)contents.data,
                                                 contents.data_length);
        }
      }
    }
  }
  loomc_allocator_free(lalloc, (void*)contents.data);
  double t5 = now_us();
  if (out_load_ms) *out_load_ms = (t5 - t4) / 1000.0;
  if (!iree_status_is_ok(st)) {
    rc = fail_status(st, "lookup_function", err_buf, err_cap);
    goto done;
  }

  hrx_hal_kernel_t* k = (hrx_hal_kernel_t*)calloc(1, sizeof(hrx_hal_kernel_t));
  if (!k) {
    write_err(err_buf, err_cap, "OOM allocating kernel");
    goto done;
  }
  uint32_t dwg = 0;
  k->executable = exec;
  exec = NULL;
  k->function = fn;
  k->default_gx = gx;
  k->default_gy = gy;
  k->default_gz = gz;
  k->pad_gx_safe = hrx_hal_classify_pad_gx_safe(kernel_symbol, &dwg);
  k->default_wg = dwg;
  *out_kernel = k;
  rc = 0;

done:
  iree_hal_executable_release(exec);
  loomc_launch_config_program_release(launch_prog);
  loomc_result_release(res);
  loomc_module_release(cfg_mod);
  loomc_source_release(cfg_src);
  loomc_module_release(mod);
  loomc_source_release(src);
  free(specs);
  return rc;
}

void hrx_hal_kernel_destroy(hrx_hal_kernel_t* kernel) {
  if (!kernel) return;
  iree_hal_executable_release(kernel->executable);
  free(kernel);
}

int hrx_hal_buffer_create(hrx_hal_runtime_t* rt, size_t byte_size,
                          hrx_hal_buffer_t** out_buf, char* err_buf,
                          size_t err_cap) {
  if (!out_buf) {
    write_err(err_buf, err_cap, "hrx_hal_buffer_create: out_buf is NULL");
    return -1;
  }
  *out_buf = NULL;
  if (!rt || !rt->pool) {
    write_err(err_buf, err_cap, "hrx_hal_buffer_create: runtime not initialized");
    return -1;
  }
  iree_hal_buffer_t* h = NULL;
  iree_status_t st = iree_hal_pool_allocate_buffer(
      rt->pool, iree_hal_make_pool_reservation_request(byte_size, 64),
      iree_infinite_timeout(), &h);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "pool_allocate_buffer", err_buf, err_cap);
  }
  hrx_hal_buffer_t* b = (hrx_hal_buffer_t*)calloc(1, sizeof(hrx_hal_buffer_t));
  if (!b) {
    iree_hal_buffer_release(h);
    write_err(err_buf, err_cap, "OOM allocating buffer");
    return -1;
  }
  b->handle = h;
  b->byte_size = byte_size;
  *out_buf = b;
  return 0;
}

static int ensure_spill_pool(hrx_hal_runtime_t* rt, char* err_buf, size_t err_cap) {
  if (rt->spill_pool) return 0;
  if (rt->spill_pool_failed) {
    write_err(err_buf, err_cap, "spill pool unavailable on this device");
    return -1;
  }
  iree_hal_pool_family_access_t accesses[2];
  memset(accesses, 0, sizeof(accesses));
  accesses[0].family = iree_hal_queue_family(rt->dispatch_queue);
  accesses[0].usage = IREE_HAL_BUFFER_USAGE_STORAGE;
  if (rt->dispatch_queue_has_transfer) {
    accesses[0].usage |= IREE_HAL_BUFFER_USAGE_TRANSFER;
  }
  iree_host_size_t access_count = 1;
  if (iree_hal_queue_family(rt->transfer_queue) == accesses[0].family) {
    accesses[0].usage |= IREE_HAL_BUFFER_USAGE_TRANSFER;
  } else {
    accesses[1].family = iree_hal_queue_family(rt->transfer_queue);
    accesses[1].usage = IREE_HAL_BUFFER_USAGE_TRANSFER;
    access_count = 2;
  }
  iree_hal_pool_scope_t scope;
  memset(&scope, 0, sizeof(scope));
  scope.family_count = access_count;
  scope.families = accesses;
  scope.host.access = IREE_HAL_MEMORY_ACCESS_ALL;
  scope.host.modes = IREE_HAL_MAPPING_MODE_SCOPED;

  iree_hal_slab_pool_options_t pool_opts;
  iree_hal_slab_pool_options_initialize(&pool_opts);
  pool_opts.trace_name = iree_make_cstring_view("strata.hrx_spill_gtt");
  iree_status_t st = iree_hal_slab_pool_create(
      rt->device_group, scope, &pool_opts, iree_allocator_system(), &rt->spill_pool);
  if (!iree_status_is_ok(st)) {
    rt->spill_pool_failed = 1;
    rt->spill_pool = NULL;
    return fail_status(st, "spill_pool_create", err_buf, err_cap);
  }
  return 0;
}

int hrx_hal_buffer_create_spill(hrx_hal_runtime_t* rt, size_t byte_size,
                                hrx_hal_buffer_t** out_buf,
                                char* err_buf, size_t err_cap) {
  if (!out_buf) {
    write_err(err_buf, err_cap, "hrx_hal_buffer_create_spill: out_buf is NULL");
    return -1;
  }
  *out_buf = NULL;
  if (!rt) {
    write_err(err_buf, err_cap, "hrx_hal_buffer_create_spill: runtime is NULL");
    return -1;
  }
  if (ensure_spill_pool(rt, err_buf, err_cap) != 0) return -1;
  iree_hal_buffer_t* h = NULL;
  iree_status_t st = iree_hal_pool_allocate_buffer(
      rt->spill_pool, iree_hal_make_pool_reservation_request(byte_size, 64),
      iree_infinite_timeout(), &h);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "spill_allocate_buffer", err_buf, err_cap);
  }
  hrx_hal_buffer_t* b = (hrx_hal_buffer_t*)calloc(1, sizeof(hrx_hal_buffer_t));
  if (!b) {
    iree_hal_buffer_release(h);
    write_err(err_buf, err_cap, "OOM allocating spill buffer");
    return -1;
  }
  b->handle = h;
  b->byte_size = byte_size;
  *out_buf = b;
  return 0;
}

#ifdef _WIN32
// Query system-wide Dedicated VRAM usage for a specific adapter LUID via PDH.
// Unlike DXGI QueryVideoMemoryInfo at startup (when self usage is 0), this captures
// VRAM already occupied by other processes before WDDM shrinks our process Budget.
static int query_win32_pdh_adapter_dedicated_usage(LUID luid, uint64_t* out_used) {
  if (out_used) *out_used = 0;
  PDH_HQUERY query = NULL;
  if (PdhOpenQueryA(NULL, 0, &query) != ERROR_SUCCESS || !query) return 0;
  char path[160];
  snprintf(path, sizeof(path),
           "\\GPU Adapter Memory(luid_0x%08x_0x%08x_phys_0)\\Dedicated Usage",
           (unsigned int)(uint32_t)luid.HighPart,
           (unsigned int)luid.LowPart);
  PDH_HCOUNTER counter = NULL;
  int ok = 0;
  if (PdhAddEnglishCounterA(query, path, 0, &counter) == ERROR_SUCCESS &&
      PdhCollectQueryData(query) == ERROR_SUCCESS) {
    PDH_FMT_COUNTERVALUE val;
    memset(&val, 0, sizeof(val));
    if (PdhGetFormattedCounterValue(counter, PDH_FMT_LARGE, NULL, &val) == ERROR_SUCCESS &&
        val.largeValue >= 0) {
      if (out_used) *out_used = (uint64_t)val.largeValue;
      ok = 1;
    }
  }
  PdhCloseQuery(query);
  return ok;
}

// Query real per-process OS-enforced local VRAM budget and current usage via DXGI 1.4.
// Returns 1 on success and fills out_avail = max(0, Budget - CurrentUsage).
static int query_win32_dxgi_local_vram(uint64_t hint_total,
                                       uint64_t* out_dedicated,
                                       uint64_t* out_budget,
                                       uint64_t* out_usage,
                                       uint64_t* out_avail,
                                       LUID* out_luid) {
  if (out_dedicated) *out_dedicated = 0;
  if (out_budget) *out_budget = 0;
  if (out_usage) *out_usage = 0;
  if (out_avail) *out_avail = 0;
  if (out_luid) memset(out_luid, 0, sizeof(*out_luid));
  IDXGIFactory1* factory = NULL;
  if (FAILED(CreateDXGIFactory1(&IID_IDXGIFactory1, (void**)&factory)) || !factory) {
    return 0;
  }
  IDXGIAdapter1* best = NULL;
  DXGI_ADAPTER_DESC1 best_desc;
  memset(&best_desc, 0, sizeof(best_desc));
  uint64_t best_diff = UINT64_MAX;
  UINT idx = 0;
  for (;; ++idx) {
    IDXGIAdapter1* ad = NULL;
    if (FAILED(IDXGIFactory1_EnumAdapters1(factory, idx, &ad)) || !ad) break;
    DXGI_ADAPTER_DESC1 desc;
    if (SUCCEEDED(IDXGIAdapter1_GetDesc1(ad, &desc)) &&
        !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
        desc.DedicatedVideoMemory > 0) {
      uint64_t ded = (uint64_t)desc.DedicatedVideoMemory;
      uint64_t diff = 0;
      if (hint_total > 0) {
        diff = (ded > hint_total) ? (ded - hint_total) : (hint_total - ded);
      } else {
        diff = UINT64_MAX - ded;
      }
      int is_amd = (desc.VendorId == 0x1002);
      int best_is_amd = (best != NULL && best_desc.VendorId == 0x1002);
      int take = 0;
      if (!best) {
        take = 1;
      } else if (hint_total > 0) {
        if (diff < best_diff || (diff == best_diff && is_amd && !best_is_amd)) take = 1;
      } else {
        if ((is_amd && !best_is_amd) || (is_amd == best_is_amd && ded > (uint64_t)best_desc.DedicatedVideoMemory)) take = 1;
      }
      if (take) {
        if (best) IDXGIAdapter1_Release(best);
        best = ad;
        best_desc = desc;
        best_diff = diff;
        continue;
      }
    }
    IDXGIAdapter1_Release(ad);
  }
  int ok = 0;
  if (best) {
    IDXGIAdapter3* ad3 = NULL;
    if (SUCCEEDED(IDXGIAdapter1_QueryInterface(best, &IID_IDXGIAdapter3, (void**)&ad3)) && ad3) {
      DXGI_QUERY_VIDEO_MEMORY_INFO info;
      memset(&info, 0, sizeof(info));
      if (SUCCEEDED(IDXGIAdapter3_QueryVideoMemoryInfo(
              ad3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
        uint64_t ded = (uint64_t)best_desc.DedicatedVideoMemory;
        uint64_t budget = (uint64_t)info.Budget;
        uint64_t usage = (uint64_t)info.CurrentUsage;
        uint64_t avail = (budget > usage) ? (budget - usage) : 0ULL;
        if (out_dedicated) *out_dedicated = ded;
        if (out_budget) *out_budget = budget;
        if (out_usage) *out_usage = usage;
        if (out_avail) *out_avail = avail;
        if (out_luid) *out_luid = best_desc.AdapterLuid;
        ok = (budget > 0);
      }
      IDXGIAdapter3_Release(ad3);
    }
    IDXGIAdapter1_Release(best);
  }
  IDXGIFactory1_Release(factory);
  return ok;
}
#endif

static int g_last_vram_has_other = 0;
static uint64_t g_last_vram_other_bytes = 0;

int hrx_hal_last_vram_other_used(uint64_t* out_other_bytes) {
  if (out_other_bytes) *out_other_bytes = g_last_vram_other_bytes;
  return g_last_vram_has_other;
}

int hrx_hal_query_vram_info(hrx_hal_runtime_t* rt,
                            uint64_t* out_total, uint64_t* out_avail,
                            char* err_buf, size_t err_cap) {
  if (out_total) *out_total = 0;
  if (out_avail) *out_avail = 0;
  g_last_vram_has_other = 0;
  g_last_vram_other_bytes = 0;
  if (!rt || !rt->device) {
    write_err(err_buf, err_cap, "hrx_hal_query_vram_info: runtime not initialized");
    return -1;
  }
  iree_hal_device_observation_t obs;
  iree_hal_device_observation_initialize(IREE_HAL_DEVICE_OBSERVATION_FLAG_MEMORY, &obs);
  iree_status_t st = iree_hal_device_sample_observation(
      rt->device, IREE_HAL_DEVICE_OBSERVATION_FLAG_MEMORY, &obs);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "device_sample_observation", err_buf, err_cap);
  }
  uint64_t hal_total = 0;
  uint64_t hal_avail = 0;
  if (obs.provided_flags & IREE_HAL_DEVICE_OBSERVATION_FLAG_MEMORY) {
    if (obs.memory.flags & IREE_HAL_DEVICE_MEMORY_OBSERVATION_FLAG_TOTAL_BYTES) {
      hal_total = (uint64_t)obs.memory.total_bytes;
    }
    if (obs.memory.flags & IREE_HAL_DEVICE_MEMORY_OBSERVATION_FLAG_AVAILABLE_BYTES) {
      hal_avail = (uint64_t)obs.memory.available_bytes;
    }
  }
#ifdef _WIN32
  const char* dxgi_env = getenv("STRATA_HRX_DXGI_VRAM");
  const int use_dxgi = (!dxgi_env || dxgi_env[0] == '\0' || strcmp(dxgi_env, "0") != 0);
  if (use_dxgi) {
    uint64_t d_ded = 0, d_budget = 0, d_usage = 0, d_avail = 0;
    LUID luid;
    memset(&luid, 0, sizeof(luid));
    if (query_win32_dxgi_local_vram(hal_total, &d_ded, &d_budget, &d_usage, &d_avail, &luid)) {
      const uint64_t raw_hal_avail = hal_avail;
      uint64_t pdh_used = 0, pdh_avail = d_avail;
      int has_pdh = 0;
      const char* pdh_env = getenv("STRATA_HRX_VRAM_PDH");
      const int use_pdh = (!pdh_env || pdh_env[0] == '\0' || strcmp(pdh_env, "0") != 0);
      if (use_pdh && query_win32_pdh_adapter_dedicated_usage(luid, &pdh_used)) {
        has_pdh = 1;
        pdh_avail = (d_ded > pdh_used) ? (d_ded - pdh_used) : 0ULL;
      }
      uint64_t eff_avail = d_avail;
      if (has_pdh && pdh_avail < eff_avail) eff_avail = pdh_avail;
      uint64_t other_used = (has_pdh && pdh_used > d_usage) ? (pdh_used - d_usage) : 0ULL;
      if (has_pdh) {
        g_last_vram_has_other = 1;
        g_last_vram_other_bytes = other_used;
      }

      static int s_logged = 0;
      const char* dbg = getenv("STRATA_HRX_VRAM_DEBUG");
      const int want_dbg = (dbg && dbg[0] != '\0' && strcmp(dbg, "0") != 0);
      const int tightened = (raw_hal_avail > 0 && eff_avail + (256ULL * 1024ULL * 1024ULL) < raw_hal_avail);
      if (want_dbg || (!s_logged && (tightened || other_used >= (256ULL * 1024ULL * 1024ULL)))) {
        s_logged = 1;
        fprintf(stderr,
                "[VRAM-WIN] ded=%.3f GiB budget=%.3f GiB self=%.3f GiB pdh_total=%.3f GiB other=%.3f GiB -> avail=%.3f GiB (HAL=%.3f GiB)%s\n",
                d_ded / (1024.0 * 1024.0 * 1024.0),
                d_budget / (1024.0 * 1024.0 * 1024.0),
                d_usage / (1024.0 * 1024.0 * 1024.0),
                pdh_used / (1024.0 * 1024.0 * 1024.0),
                other_used / (1024.0 * 1024.0 * 1024.0),
                eff_avail / (1024.0 * 1024.0 * 1024.0),
                raw_hal_avail / (1024.0 * 1024.0 * 1024.0),
                tightened ? " [TIGHTENED]" : "");
      }
      if (hal_total == 0) hal_total = d_ded;
      if (hal_avail == 0 || eff_avail < hal_avail) hal_avail = eff_avail;
    }
  }
#endif
  if (out_total) *out_total = hal_total;
  if (out_avail) *out_avail = hal_avail;
  return 0;
}

static int validate_buf_range(const hrx_hal_buffer_t* buf, size_t offset,
                              size_t byte_size, const char* fn,
                              char* err_buf, size_t err_cap) {
  if (!buf || !buf->handle) {
    if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "%s: NULL buffer", fn);
    return -1;
  }
  if (offset > buf->byte_size || byte_size > buf->byte_size - offset) {
    if (err_buf && err_cap > 0) {
      snprintf(err_buf, err_cap, "%s: range [%zu, +%zu) exceeds buffer size %zu",
               fn, offset, byte_size, buf->byte_size);
    }
    return -1;
  }
  return 0;
}

static int ensure_upload_sem(hrx_hal_runtime_t* rt, char* err_buf, size_t err_cap) {
  if (rt->upload_sem) return 0;
  iree_status_t st = iree_hal_semaphore_create(
      rt->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &rt->upload_sem);
  if (!iree_status_is_ok(st)) {
    rt->upload_sem = NULL;
    rt->upload_sem_val = 0;
    return fail_status(st, "sem_create_upload", err_buf, err_cap);
  }
  rt->upload_sem_val = 0;
  return 0;
}

int hrx_hal_buffer_upload(hrx_hal_runtime_t* rt, hrx_hal_buffer_t* buf,
                          const void* src, size_t byte_size, char* err_buf,
                          size_t err_cap) {
  if (!rt || !src) {
    write_err(err_buf, err_cap, "hrx_hal_buffer_upload: NULL argument");
    return -1;
  }
  if (validate_buf_range(buf, 0, byte_size, "hrx_hal_buffer_upload", err_buf, err_cap) != 0) {
    return -1;
  }
  if (ensure_upload_sem(rt, err_buf, err_cap) != 0) {
    return -1;
  }
  uint64_t val = rt->upload_sem_val + 1;
  iree_hal_semaphore_list_t sig = {1, &rt->upload_sem, &val};
  iree_hal_queue_t* q = (hrx_hal_fast_sync_io() && rt->dispatch_queue_has_transfer)
                            ? rt->dispatch_queue
                            : rt->transfer_queue;
  iree_status_t st = iree_hal_queue_upload_linear(
      q, iree_hal_semaphore_list_empty(), sig, src,
      buf->handle, 0, byte_size, NULL);
  if (iree_status_is_ok(st)) {
    rt->upload_sem_val = val;
    st = hrx_hal_sync_wait_sz(rt->upload_sem, val, byte_size);
    if (!iree_status_is_ok(st)) {
      iree_hal_semaphore_release(rt->upload_sem);
      rt->upload_sem = NULL;
      rt->upload_sem_val = 0;
    }
  }
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "buffer_upload", err_buf, err_cap);
  }
  return 0;
}

int hrx_hal_buffer_download(hrx_hal_runtime_t* rt, hrx_hal_buffer_t* buf,
                            void* dst, size_t byte_size, char* err_buf,
                            size_t err_cap) {
  if (!rt || !dst) {
    write_err(err_buf, err_cap, "hrx_hal_buffer_download: NULL argument");
    return -1;
  }
  if (validate_buf_range(buf, 0, byte_size, "hrx_hal_buffer_download", err_buf, err_cap) != 0) {
    return -1;
  }
  iree_hal_semaphore_t* sem = NULL;
  iree_status_t st = iree_hal_semaphore_create(
      rt->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &sem);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "sem_create_download", err_buf, err_cap);
  }
  uint64_t val = 1;
  iree_hal_semaphore_list_t sig = {1, &sem, &val};
  iree_hal_queue_t* q = (hrx_hal_fast_sync_io() && rt->dispatch_queue_has_transfer)
                            ? rt->dispatch_queue
                            : rt->transfer_queue;
  st = iree_hal_queue_download_linear(q,
                                      iree_hal_semaphore_list_empty(), sig,
                                      buf->handle, 0, dst, byte_size, NULL);
  if (iree_status_is_ok(st)) {
    st = hrx_hal_sync_wait_sz(sem, 1, byte_size);
  }
  iree_hal_semaphore_release(sem);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "buffer_download", err_buf, err_cap);
  }
  return 0;
}

int hrx_hal_buffers_download_batch(hrx_hal_runtime_t* rt,
                                   const hrx_hal_host_read_t* reads,
                                   size_t read_count,
                                   char* err_buf, size_t err_cap) {
  if (!rt) {
    write_err(err_buf, err_cap, "hrx_hal_buffers_download_batch: NULL runtime");
    return -1;
  }
  if (read_count == 0) return 0;
  if (!reads || read_count > HRX_HAL_MAX_HOST_READS) {
    write_err(err_buf, err_cap, "hrx_hal_buffers_download_batch: invalid argument");
    return -1;
  }
  iree_hal_transfer_region_t d_regions[HRX_HAL_MAX_HOST_READS];
  iree_hal_transfer_operation_t d_ops[HRX_HAL_MAX_HOST_READS];
  memset(d_regions, 0, sizeof(d_regions));
  memset(d_ops, 0, sizeof(d_ops));
  size_t op_count = 0;
  size_t total_bytes = 0;
  for (size_t i = 0; i < read_count; ++i) {
    if (reads[i].byte_size == 0) continue;
    if (!reads[i].dst) {
      write_err(err_buf, err_cap, "hrx_hal_buffers_download_batch: NULL dst");
      return -1;
    }
    if (validate_buf_range(reads[i].buffer, reads[i].src_offset, reads[i].byte_size,
                           "hrx_hal_buffers_download_batch", err_buf, err_cap) != 0) {
      return -1;
    }
    d_regions[op_count].row_length = reads[i].byte_size;
    d_regions[op_count].row_count = 1;
    d_regions[op_count].slice_count = 1;
    d_ops[op_count].type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD;
    d_ops[op_count].download.source_buffer = reads[i].buffer->handle;
    d_ops[op_count].download.source_offset = reads[i].src_offset;
    d_ops[op_count].download.target = reads[i].dst;
    d_ops[op_count].download.region = &d_regions[op_count];
    op_count++;
    if (reads[i].byte_size > SIZE_MAX - total_bytes) {
      total_bytes = SIZE_MAX;
    } else {
      total_bytes += reads[i].byte_size;
    }
  }
  if (op_count == 0) return 0;

  iree_hal_semaphore_t* sem = NULL;
  iree_status_t st = iree_hal_semaphore_create(
      rt->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &sem);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "sem_create_download_batch", err_buf, err_cap);
  }
  uint64_t val = 1;
  iree_hal_semaphore_list_t sig = {1, &sem, &val};
  iree_hal_queue_t* q = (hrx_hal_fast_sync_io() && rt->dispatch_queue_has_transfer)
                            ? rt->dispatch_queue
                            : rt->transfer_queue;
  st = iree_hal_queue_transfer(q, iree_hal_semaphore_list_empty(), sig,
                               op_count, d_ops, NULL);
  if (iree_status_is_ok(st)) {
    st = hrx_hal_sync_wait_sz(sem, 1, total_bytes);
  }
  iree_hal_semaphore_release(sem);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "buffers_download_batch", err_buf, err_cap);
  }
  return 0;
}

void hrx_hal_buffer_destroy(hrx_hal_buffer_t* buf) {
  if (!buf) return;
  iree_hal_buffer_release(buf->handle);
  free(buf);
}

int hrx_hal_run_sync_sequence(hrx_hal_runtime_t* rt,
                              const hrx_hal_dispatch_desc_t* dispatches,
                              size_t count, double* out_elapsed_us,
                              char* err_buf, size_t err_cap) {
  iree_hal_semaphore_t* sem = NULL;
  iree_status_t st = iree_hal_semaphore_create(
      rt->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &sem);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "sem_create_sync", err_buf, err_cap);
  }
  uint64_t timeline = 0;
  double t0 = now_us();
  for (size_t i = 0; i < count; ++i) {
    const hrx_hal_dispatch_desc_t* d = &dispatches[i];
    iree_hal_buffer_ref_t refs[16];
    if (d->buffer_count > 16) {
      iree_hal_semaphore_release(sem);
      write_err(err_buf, err_cap, "too many bindings (>16)");
      return -1;
    }
    if (!d->kernel) {
      st = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "null kernel in dispatch");
      break;
    }
    for (size_t b = 0; b < d->buffer_count; ++b) {
      if (!d->buffers || !d->buffers[b] || !d->buffers[b]->handle) {
        st = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "null buffer binding in dispatch");
        break;
      }
      refs[b] = iree_hal_make_buffer_ref(d->buffers[b]->handle, 0,
                                         d->buffers[b]->byte_size);
    }
    if (!iree_status_is_ok(st)) break;
    iree_hal_buffer_ref_list_t bindings = {d->buffer_count, refs};
    uint64_t sig_val = ++timeline;
    iree_hal_semaphore_list_t sig = {1, &sem, &sig_val};
    uint32_t gx = d->grid_x ? d->grid_x : d->kernel->default_gx;
    uint32_t gy = d->grid_y ? d->grid_y : d->kernel->default_gy;
    uint32_t gz = d->grid_z ? d->grid_z : d->kernel->default_gz;
    st = iree_hal_queue_dispatch(
        rt->dispatch_queue, iree_hal_semaphore_list_empty(), sig,
        d->kernel->executable, d->kernel->function,
        iree_hal_make_static_dispatch_config(gx, gy, gz),
        iree_const_byte_span_empty(), bindings, NULL,
        IREE_HAL_DISPATCH_FLAG_NONE);
    if (iree_status_is_ok(st)) {
      st = iree_hal_semaphore_wait(sem, sig_val, iree_infinite_timeout(),
                                   IREE_ASYNC_WAIT_FLAG_NONE);
    }
    if (!iree_status_is_ok(st)) {
      iree_hal_semaphore_release(sem);
      return fail_status(st, "sync_dispatch", err_buf, err_cap);
    }
  }
  double t1 = now_us();
  if (out_elapsed_us) *out_elapsed_us = t1 - t0;
  iree_hal_semaphore_release(sem);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "sync_dispatch_arg", err_buf, err_cap);
  }
  return 0;
}

int hrx_hal_run_command_buffer(hrx_hal_runtime_t* rt,
                               const hrx_hal_dispatch_desc_t* dispatches,
                               size_t count, int insert_barriers,
                               double* out_record_us, double* out_exec_us,
                               char* err_buf, size_t err_cap) {
  iree_hal_command_buffer_t* cmd = NULL;
  iree_hal_semaphore_t* sem = NULL;
  iree_status_t st = iree_hal_command_buffer_create(
      iree_hal_queue_family(rt->dispatch_queue),
      hrx_hal_cmdbuf_mode_with_profile(IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT),
      IREE_HAL_COMMAND_CATEGORY_DISPATCH, /*binding_capacity=*/0, &cmd);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "cmd_create", err_buf, err_cap);
  }
  st = iree_hal_semaphore_create(rt->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                                 0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &sem);
  if (!iree_status_is_ok(st)) {
    iree_hal_command_buffer_release(cmd);
    return fail_status(st, "sem_create_cmd", err_buf, err_cap);
  }

  const iree_hal_memory_barrier_t mem_barrier = {
      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE |
          IREE_HAL_ACCESS_SCOPE_MEMORY_WRITE,
      IREE_HAL_ACCESS_SCOPE_DISPATCH_READ | IREE_HAL_ACCESS_SCOPE_MEMORY_READ,
  };
  const iree_hal_barrier_t exec_barrier = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .flags = IREE_HAL_BARRIER_FLAG_NONE,
      .effects = {0},
      .memory_barrier_count = 1,
      .memory_barriers = &mem_barrier,
      .buffer_barrier_count = 0,
      .buffer_barriers = NULL,
  };

  double tr0 = now_us();
  st = iree_hal_command_buffer_begin(cmd);
  for (size_t i = 0; i < count && iree_status_is_ok(st); ++i) {
    const hrx_hal_dispatch_desc_t* d = &dispatches[i];
    iree_hal_buffer_ref_t refs[16];
    if (d->buffer_count > 16) {
      st = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "too many bindings (>16)");
      break;
    }
    if (!d->kernel) {
      st = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "null kernel in dispatch");
      break;
    }
    for (size_t b = 0; b < d->buffer_count; ++b) {
      if (!d->buffers || !d->buffers[b] || !d->buffers[b]->handle) {
        st = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "null buffer binding in dispatch");
        break;
      }
      refs[b] = iree_hal_make_buffer_ref(d->buffers[b]->handle, 0,
                                         d->buffers[b]->byte_size);
    }
    if (!iree_status_is_ok(st)) break;
    iree_hal_buffer_ref_list_t bindings = {d->buffer_count, refs};
    uint32_t gx = d->grid_x ? d->grid_x : d->kernel->default_gx;
    uint32_t gy = d->grid_y ? d->grid_y : d->kernel->default_gy;
    uint32_t gz = d->grid_z ? d->grid_z : d->kernel->default_gz;
    st = iree_hal_command_buffer_dispatch(
        cmd, d->kernel->executable, d->kernel->function,
        iree_hal_make_static_dispatch_config(gx, gy, gz),
        iree_const_byte_span_empty(), bindings, IREE_HAL_DISPATCH_FLAG_NONE);
    if (iree_status_is_ok(st) && insert_barriers && i + 1 < count) {
      st = iree_hal_command_buffer_barrier(cmd, &exec_barrier);
    }
  }
  if (iree_status_is_ok(st)) {
    st = iree_hal_command_buffer_end(cmd);
  }
  double tr1 = now_us();
  if (out_record_us) *out_record_us = tr1 - tr0;
  if (!iree_status_is_ok(st)) {
    iree_hal_semaphore_release(sem);
    iree_hal_command_buffer_release(cmd);
    return fail_status(st, "cmd_record", err_buf, err_cap);
  }

  uint64_t sig_val = 1;
  iree_hal_semaphore_list_t sig = {1, &sem, &sig_val};
  double te0 = now_us();
  st = iree_hal_queue_execute(rt->dispatch_queue,
                              iree_hal_semaphore_list_empty(), sig, cmd,
                              iree_hal_buffer_binding_table_empty(),
                              IREE_HAL_QUEUE_EXECUTE_FLAG_NONE);
  if (iree_status_is_ok(st)) {
    st = iree_hal_semaphore_wait(sem, 1, iree_infinite_timeout(),
                                 IREE_ASYNC_WAIT_FLAG_NONE);
  }
  double te1 = now_us();
  if (out_exec_us) *out_exec_us = te1 - te0;

  iree_hal_semaphore_release(sem);
  iree_hal_command_buffer_release(cmd);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "cmd_execute", err_buf, err_cap);
  }
  return 0;
}

int hrx_hal_buffer_upload_slice(hrx_hal_runtime_t* rt, hrx_hal_buffer_t* buf,
                                size_t dst_offset, const void* src,
                                size_t byte_size, char* err_buf,
                                size_t err_cap) {
  if (!rt || !src) {
    write_err(err_buf, err_cap, "hrx_hal_buffer_upload_slice: NULL argument");
    return -1;
  }
  if (validate_buf_range(buf, dst_offset, byte_size, "hrx_hal_buffer_upload_slice", err_buf, err_cap) != 0) {
    return -1;
  }
  if (ensure_upload_sem(rt, err_buf, err_cap) != 0) {
    return -1;
  }
  uint64_t val = rt->upload_sem_val + 1;
  iree_hal_semaphore_list_t sig = {1, &rt->upload_sem, &val};
  iree_hal_queue_t* q = (hrx_hal_fast_sync_io() && rt->dispatch_queue_has_transfer)
                            ? rt->dispatch_queue
                            : rt->transfer_queue;
  iree_status_t st = iree_hal_queue_upload_linear(
      q, iree_hal_semaphore_list_empty(), sig, src,
      buf->handle, dst_offset, byte_size, NULL);
  if (iree_status_is_ok(st)) {
    rt->upload_sem_val = val;
    st = hrx_hal_sync_wait_sz(rt->upload_sem, val, byte_size);
    if (!iree_status_is_ok(st)) {
      iree_hal_semaphore_release(rt->upload_sem);
      rt->upload_sem = NULL;
      rt->upload_sem_val = 0;
    }
  }
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "buffer_upload_slice", err_buf, err_cap);
  }
  return 0;
}

int hrx_hal_buffer_copy_slice(hrx_hal_runtime_t* rt,
                              hrx_hal_buffer_t* dst,
                              size_t dst_offset,
                              hrx_hal_buffer_t* src,
                              size_t src_offset,
                              size_t byte_size,
                              char* err_buf,
                              size_t err_cap) {
  if (!rt) {
    write_err(err_buf, err_cap, "hrx_hal_buffer_copy_slice: NULL argument");
    return -1;
  }
  if (validate_buf_range(dst, dst_offset, byte_size,
                         "hrx_hal_buffer_copy_slice(dst)", err_buf,
                         err_cap) != 0) {
    return -1;
  }
  if (validate_buf_range(src, src_offset, byte_size,
                         "hrx_hal_buffer_copy_slice(src)", err_buf,
                         err_cap) != 0) {
    return -1;
  }
  if (byte_size == 0) {
    return 0;
  }
  iree_hal_command_buffer_t* cmd = NULL;
  iree_hal_semaphore_t* sem = NULL;
  iree_hal_queue_t* copy_q = (hrx_hal_fast_sync_io() && rt->dispatch_queue_has_transfer)
                                 ? rt->dispatch_queue
                                 : rt->transfer_queue;
  iree_status_t st = iree_hal_command_buffer_create(
      iree_hal_queue_family(copy_q),
      IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
      IREE_HAL_COMMAND_CATEGORY_TRANSFER, /*binding_capacity=*/0, &cmd);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "cmd_create_copy_slice", err_buf, err_cap);
  }
  st = iree_hal_semaphore_create(
      rt->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &sem);
  if (!iree_status_is_ok(st)) {
    iree_hal_command_buffer_release(cmd);
    return fail_status(st, "sem_create_copy_slice", err_buf, err_cap);
  }
  st = iree_hal_command_buffer_begin(cmd);
  if (iree_status_is_ok(st)) {
    iree_hal_buffer_ref_t src_ref =
        iree_hal_make_buffer_ref(src->handle, src_offset, byte_size);
    iree_hal_buffer_ref_t dst_ref =
        iree_hal_make_buffer_ref(dst->handle, dst_offset, byte_size);
    st = iree_hal_command_buffer_copy_buffer_linear(
        cmd, src_ref, dst_ref, IREE_HAL_COPY_FLAG_NONE);
  }
  if (iree_status_is_ok(st)) {
    st = iree_hal_command_buffer_end(cmd);
  }
  if (!iree_status_is_ok(st)) {
    iree_hal_semaphore_release(sem);
    iree_hal_command_buffer_release(cmd);
    return fail_status(st, "cmd_record_copy_slice", err_buf, err_cap);
  }
  uint64_t val = 1;
  iree_hal_semaphore_list_t sig = {1, &sem, &val};
  st = iree_hal_queue_execute(copy_q,
                              iree_hal_semaphore_list_empty(), sig, cmd,
                              iree_hal_buffer_binding_table_empty(),
                              IREE_HAL_QUEUE_EXECUTE_FLAG_NONE);
  if (iree_status_is_ok(st)) {
    st = hrx_hal_sync_wait_sz(sem, 1, byte_size);
  }
  iree_hal_semaphore_release(sem);
  iree_hal_command_buffer_release(cmd);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "buffer_copy_slice", err_buf, err_cap);
  }
  return 0;
}

int hrx_hal_buffer_copy_slices_batch(hrx_hal_runtime_t* rt,
                                     const hrx_hal_copy_slice_t* copies,
                                     size_t count,
                                     char* err_buf,
                                     size_t err_cap) {
  if (!rt) {
    write_err(err_buf, err_cap, "hrx_hal_buffer_copy_slices_batch: NULL rt");
    return -1;
  }
  if (count == 0) return 0;
  if (!copies) {
    write_err(err_buf, err_cap, "hrx_hal_buffer_copy_slices_batch: NULL copies");
    return -1;
  }
  size_t total_bytes = 0;
  for (size_t i = 0; i < count; ++i) {
    if (copies[i].byte_size == 0) continue;
    if (validate_buf_range(copies[i].dst, copies[i].dst_offset, copies[i].byte_size,
                           "copy_slices_batch(dst)", err_buf, err_cap) != 0 ||
        validate_buf_range(copies[i].src, copies[i].src_offset, copies[i].byte_size,
                           "copy_slices_batch(src)", err_buf, err_cap) != 0) {
      return -1;
    }
    total_bytes += copies[i].byte_size;
  }
  if (total_bytes == 0) return 0;
  iree_hal_queue_t* copy_q = (hrx_hal_fast_sync_io() && rt->dispatch_queue_has_transfer)
                                 ? rt->dispatch_queue
                                 : rt->transfer_queue;
  iree_hal_command_buffer_t* cmd = NULL;
  iree_hal_semaphore_t* sem = NULL;
  iree_status_t st = iree_hal_command_buffer_create(
      iree_hal_queue_family(copy_q),
      IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT,
      IREE_HAL_COMMAND_CATEGORY_TRANSFER, /*binding_capacity=*/0, &cmd);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "cmd_create_copy_batch", err_buf, err_cap);
  }
  st = iree_hal_semaphore_create(
      rt->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &sem);
  if (!iree_status_is_ok(st)) {
    iree_hal_command_buffer_release(cmd);
    return fail_status(st, "sem_create_copy_batch", err_buf, err_cap);
  }
  st = iree_hal_command_buffer_begin(cmd);
  for (size_t i = 0; i < count && iree_status_is_ok(st); ++i) {
    if (copies[i].byte_size == 0) continue;
    iree_hal_buffer_ref_t src_ref =
        iree_hal_make_buffer_ref(copies[i].src->handle, copies[i].src_offset, copies[i].byte_size);
    iree_hal_buffer_ref_t dst_ref =
        iree_hal_make_buffer_ref(copies[i].dst->handle, copies[i].dst_offset, copies[i].byte_size);
    st = iree_hal_command_buffer_copy_buffer_linear(
        cmd, src_ref, dst_ref, IREE_HAL_COPY_FLAG_NONE);
  }
  if (iree_status_is_ok(st)) {
    st = iree_hal_command_buffer_end(cmd);
  }
  if (!iree_status_is_ok(st)) {
    iree_hal_semaphore_release(sem);
    iree_hal_command_buffer_release(cmd);
    return fail_status(st, "cmd_record_copy_batch", err_buf, err_cap);
  }
  uint64_t val = 1;
  iree_hal_semaphore_list_t sig = {1, &sem, &val};
  st = iree_hal_queue_execute(copy_q,
                              iree_hal_semaphore_list_empty(), sig, cmd,
                              iree_hal_buffer_binding_table_empty(),
                              IREE_HAL_QUEUE_EXECUTE_FLAG_NONE);
  if (iree_status_is_ok(st)) {
    st = iree_hal_semaphore_wait(sem, 1, iree_infinite_timeout(),
                                 IREE_ASYNC_WAIT_FLAG_NONE);
  }
  iree_hal_semaphore_release(sem);
  iree_hal_command_buffer_release(cmd);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "buffer_copy_slices_batch", err_buf, err_cap);
  }
  return 0;
}

static int cmp_double(const void* a, const void* b) {
  double da = *(const double*)a;
  double db = *(const double*)b;
  return (da > db) - (da < db);
}

int hrx_hal_run_command_buffer_iter(hrx_hal_runtime_t* rt,
                                    const hrx_hal_dispatch_desc_t* dispatches,
                                    size_t count, int insert_barriers,
                                    int warmup_iters, int bench_iters,
                                    double* out_p50_exec_us,
                                    double* out_min_exec_us,
                                    double* out_record_us,
                                    char* err_buf, size_t err_cap) {
  if (!rt || (!dispatches && count > 0) || warmup_iters < 0 || bench_iters < 0) {
    write_err(err_buf, err_cap, "hrx_hal_run_command_buffer_iter: invalid argument");
    return -1;
  }
  int total = warmup_iters + bench_iters;
  double* samples = (double*)calloc((size_t)(bench_iters > 0 ? bench_iters : 1), sizeof(double));
  if (!samples) {
    write_err(err_buf, err_cap, "OOM allocating samples");
    return -1;
  }
  double last_rec = 0.0;
  for (int it = 0; it < total; ++it) {
    double rec = 0.0, exec = 0.0;
    int rc = hrx_hal_run_command_buffer(rt, dispatches, count, insert_barriers,
                                        &rec, &exec, err_buf, err_cap);
    if (rc != 0) {
      free(samples);
      return rc;
    }
    last_rec = rec;
    if (it >= warmup_iters) {
      samples[it - warmup_iters] = exec;
    }
  }
  if (bench_iters > 0) {
    qsort(samples, (size_t)bench_iters, sizeof(double), cmp_double);
    if (out_min_exec_us) *out_min_exec_us = samples[0];
    if (out_p50_exec_us) *out_p50_exec_us = samples[bench_iters / 2];
  }
  if (out_record_us) *out_record_us = last_rec;
  free(samples);
  return 0;
}

struct hrx_hal_cmdbuf_t {
  iree_hal_command_buffer_t* cmd;
  iree_hal_semaphore_t* sem;
  uint64_t timeline;
  uint64_t io_pending;  // timeline value hrx_hal_cmdbuf_wait_io still has to wait for (0 = nothing in flight)
  double io_t0;
};

int hrx_hal_cmdbuf_create(hrx_hal_runtime_t* rt,
                          const hrx_hal_dispatch_desc_t* dispatches,
                          size_t count, int insert_barriers,
                          hrx_hal_cmdbuf_t** out_cmd,
                          double* out_record_us,
                          char* err_buf, size_t err_cap) {
  *out_cmd = NULL;
  hrx_hal_cmdbuf_t* c = (hrx_hal_cmdbuf_t*)calloc(1, sizeof(*c));
  if (!c) {
    write_err(err_buf, err_cap, "OOM allocating hrx_hal_cmdbuf_t");
    return -1;
  }
  iree_status_t st = iree_hal_command_buffer_create(
      iree_hal_queue_family(rt->dispatch_queue),
      hrx_hal_cmdbuf_mode_with_profile((iree_hal_command_buffer_mode_t)0),
      IREE_HAL_COMMAND_CATEGORY_DISPATCH, /*binding_capacity=*/0, &c->cmd);
  if (!iree_status_is_ok(st)) {
    free(c);
    return fail_status(st, "reusable_cmd_create", err_buf, err_cap);
  }
  st = iree_hal_semaphore_create(rt->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                                 0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &c->sem);
  if (!iree_status_is_ok(st)) {
    iree_hal_command_buffer_release(c->cmd);
    free(c);
    return fail_status(st, "reusable_sem_create", err_buf, err_cap);
  }
  // STRATA_HRX_BARRIER_SCOPE: 2 = execution-only (CS_PARTIAL_FLUSH, no ACQUIRE_MEM; opt-in test),
  // 1 = dispatch-only + shader cache barriers inside the command buffer (default),
  // 0 = system-scope barrier (whole L2 writeback + invalidate) between dispatches.
  int bscope = 1;
  const char* env_bs = getenv("STRATA_HRX_BARRIER_SCOPE");
  if (env_bs && env_bs[0] != '\0') bscope = atoi(env_bs);
  // STRATA_HRX_GRID_STALL_PAD: 0=off (default), 1=conservative [G] allowlist,
  // 2=extended ([G] + companion guard patches). gfx12 only.
  int stall_pad_mode = 0;
  const char* env_sp = getenv("STRATA_HRX_GRID_STALL_PAD");
  if (env_sp && env_sp[0] != '\0') {
    stall_pad_mode = atoi(env_sp);
    if (stall_pad_mode < 0) stall_pad_mode = 0;
  }
  const int stall_pad_gfx12 = (stall_pad_mode > 0) ? hrx_hal_runtime_is_gfx12(rt) : 0;
  const char* env_sl = getenv("STRATA_HRX_GRID_STALL_LOG");
  const int stall_pad_log = (env_sl && env_sl[0] != '\0' && atoi(env_sl) != 0) ? 1 : 0;
  uint32_t stall_padded = 0;
  const iree_hal_memory_barrier_t system_mem_barrier = {
      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE | IREE_HAL_ACCESS_SCOPE_MEMORY_WRITE,
      IREE_HAL_ACCESS_SCOPE_DISPATCH_READ | IREE_HAL_ACCESS_SCOPE_MEMORY_READ};
  const iree_hal_memory_barrier_t mem_barrier =
      (bscope == 1)
          ? (iree_hal_memory_barrier_t){IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE,
                                        IREE_HAL_ACCESS_SCOPE_DISPATCH_READ}
          : system_mem_barrier;
  const iree_hal_barrier_t exec_barrier = {
      .source_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = IREE_HAL_EXECUTION_STAGE_DISPATCH,
      .flags = IREE_HAL_BARRIER_FLAG_NONE,
      .effects = {0},
      .memory_barrier_count = (bscope == 2) ? 0 : 1,
      .memory_barriers = (bscope == 2) ? NULL : &mem_barrier,
      .buffer_barrier_count = 0,
      .buffer_barriers = NULL,
  };
  iree_hal_barrier_t system_barrier = exec_barrier;
  system_barrier.memory_barrier_count = 1;
  system_barrier.memory_barriers = &system_mem_barrier;
  double tr0 = now_us();
  st = iree_hal_command_buffer_begin(c->cmd);
  // Dispatch-only barriers never touch L2, and queue_execute adds no visibility of its own (iree/hal/queue.h),
  // so bracket the command buffer: drop L2 lines that predate host/transfer uploads, publish results for downloads.
  if (iree_status_is_ok(st) && (bscope == 1 || bscope == 2)) {
    st = iree_hal_command_buffer_barrier(c->cmd, &system_barrier);
  }
  for (size_t i = 0; i < count && iree_status_is_ok(st); ++i) {
    const hrx_hal_dispatch_desc_t* d = &dispatches[i];
    iree_hal_buffer_ref_t refs[16];
    if (d->buffer_count > 16) {
      st = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "too many bindings (>16)");
      break;
    }
    if (!d->kernel) {
      st = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "null kernel in dispatch");
      break;
    }
    for (size_t b = 0; b < d->buffer_count; ++b) {
      if (!d->buffers || !d->buffers[b] || !d->buffers[b]->handle) {
        st = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "null buffer binding in dispatch");
        break;
      }
      refs[b] = iree_hal_make_buffer_ref(d->buffers[b]->handle, 0,
                                         d->buffers[b]->byte_size);
    }
    if (!iree_status_is_ok(st)) break;
    iree_hal_buffer_ref_list_t bindings = {d->buffer_count, refs};
    uint32_t gx = d->grid_x ? d->grid_x : d->kernel->default_gx;
    uint32_t gy = d->grid_y ? d->grid_y : d->kernel->default_gy;
    uint32_t gz = d->grid_z ? d->grid_z : d->kernel->default_gz;
    // Note: Do NOT increment gx on the host after compilation; Loom proves bx < launch_config.gx
    // and folds away `if (row < rows)` guards when rows % rpw == 0. Grid-stall padding must be
    // applied inside `.loom` `kernel.launch.config` instead.
    (void)stall_pad_gfx12;
    (void)stall_pad_mode;
    (void)stall_padded;
    st = iree_hal_command_buffer_dispatch(
        c->cmd, d->kernel->executable, d->kernel->function,
        iree_hal_make_static_dispatch_config(gx, gy, gz),
        iree_const_byte_span_empty(), bindings, IREE_HAL_DISPATCH_FLAG_NONE);
    if (iree_status_is_ok(st) && i + 1 < count &&
        (insert_barriers == 1 || (insert_barriers == 2 && d->barrier_after))) {
      st = iree_hal_command_buffer_barrier(c->cmd, &exec_barrier);
    }
  }
  if (iree_status_is_ok(st) && (bscope == 1 || bscope == 2)) {
    st = iree_hal_command_buffer_barrier(c->cmd, &system_barrier);
  }
  if (iree_status_is_ok(st)) {
    st = iree_hal_command_buffer_end(c->cmd);
  }
  if (stall_pad_log && stall_pad_mode > 0 && stall_pad_gfx12) {
    fprintf(stderr, "[hrx_hal] grid_stall_pad mode=%d padded=%u/%zu\n",
            stall_pad_mode, stall_padded, count);
  }
  double tr1 = now_us();
  if (out_record_us) *out_record_us = tr1 - tr0;
  if (!iree_status_is_ok(st)) {
    iree_hal_semaphore_release(c->sem);
    iree_hal_command_buffer_release(c->cmd);
    free(c);
    return fail_status(st, "reusable_cmd_record", err_buf, err_cap);
  }
  *out_cmd = c;
  return 0;
}

int hrx_hal_cmdbuf_execute(hrx_hal_runtime_t* rt, hrx_hal_cmdbuf_t* c,
                           double* out_exec_us, char* err_buf, size_t err_cap) {
  if (!rt || !c) {
    write_err(err_buf, err_cap, "hrx_hal_cmdbuf_execute: NULL runtime or cmdbuf");
    return -1;
  }
  if (c->io_pending) {
    write_err(err_buf, err_cap, "hrx_hal_cmdbuf_execute: async IO still in flight");
    return -1;
  }
  uint64_t sig_val = ++c->timeline;
  iree_hal_semaphore_list_t sig = {1, &c->sem, &sig_val};
  double te0 = now_us();
  iree_status_t st = iree_hal_queue_execute(
      rt->dispatch_queue, iree_hal_semaphore_list_empty(), sig, c->cmd,
      iree_hal_buffer_binding_table_empty(), IREE_HAL_QUEUE_EXECUTE_FLAG_NONE);
  if (iree_status_is_ok(st)) {
    st = hrx_hal_sem_wait_hybrid(c->sem, sig_val);
  }
  double te1 = now_us();
  if (out_exec_us) *out_exec_us = te1 - te0;
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "reusable_cmd_exec", err_buf, err_cap);
  }
  return 0;
}

int hrx_hal_cmdbuf_submit_io_multi(hrx_hal_runtime_t* rt, hrx_hal_cmdbuf_t* c,
                                   const hrx_hal_host_write_t* writes, size_t write_count,
                                   const hrx_hal_host_read_t* reads, size_t read_count,
                                   char* err_buf, size_t err_cap) {
  if (!rt || !c || !writes || !write_count || write_count > HRX_HAL_MAX_HOST_WRITES ||
      read_count > HRX_HAL_MAX_HOST_READS || (read_count > 0 && !reads)) {
    write_err(err_buf, err_cap, "hrx_hal_cmdbuf_submit_io_multi: invalid argument");
    return -1;
  }
  if (c->io_pending) {
    write_err(err_buf, err_cap, "hrx_hal_cmdbuf_submit_io_multi: previous submission not waited for");
    return -1;
  }
  iree_hal_transfer_region_t regions[HRX_HAL_MAX_HOST_WRITES];
  iree_hal_transfer_operation_t ops[HRX_HAL_MAX_HOST_WRITES];
  memset(regions, 0, sizeof(regions));
  memset(ops, 0, sizeof(ops));
  for (size_t i = 0; i < write_count; ++i) {
    if (!writes[i].src || !writes[i].byte_size ||
        validate_buf_range(writes[i].buffer, 0, writes[i].byte_size, "hrx_hal_cmdbuf_submit_io_multi(write)", err_buf, err_cap) != 0) {
      if (!writes[i].src || !writes[i].byte_size) write_err(err_buf, err_cap, "hrx_hal_cmdbuf_submit_io_multi: empty write");
      return -1;
    }
    regions[i].row_length = writes[i].byte_size;
    regions[i].row_count = 1;
    regions[i].slice_count = 1;
    ops[i].type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD;
    ops[i].upload.source = writes[i].src;
    ops[i].upload.target_buffer = writes[i].buffer->handle;
    ops[i].upload.target_offset = 0;
    ops[i].upload.region = &regions[i];
  }

  iree_hal_transfer_region_t d_regions[HRX_HAL_MAX_HOST_READS];
  iree_hal_transfer_operation_t d_ops[HRX_HAL_MAX_HOST_READS];
  memset(d_regions, 0, sizeof(d_regions));
  memset(d_ops, 0, sizeof(d_ops));
  size_t d_count = 0;
  for (size_t i = 0; i < read_count; ++i) {
    if (reads[i].byte_size == 0) continue;
    if (!reads[i].dst) {
      write_err(err_buf, err_cap, "hrx_hal_cmdbuf_submit_io_multi: NULL read dst");
      return -1;
    }
    if (validate_buf_range(reads[i].buffer, reads[i].src_offset, reads[i].byte_size,
                           "hrx_hal_cmdbuf_submit_io_multi(read)", err_buf, err_cap) != 0) {
      return -1;
    }
    d_regions[d_count].row_length = reads[i].byte_size;
    d_regions[d_count].row_count = 1;
    d_regions[d_count].slice_count = 1;
    d_ops[d_count].type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD;
    d_ops[d_count].download.source_buffer = reads[i].buffer->handle;
    d_ops[d_count].download.source_offset = reads[i].src_offset;
    d_ops[d_count].download.target = reads[i].dst;
    d_ops[d_count].download.region = &d_regions[d_count];
    d_count++;
  }

  // upload (v1) -> execute (v2) [-> download batch (v3)]; default (NULL) transfer barriers keep system visibility on both ends.
  // Use dispatch_queue for per-token synchronous IO when STRATA_HRX_IO_SAME_QUEUE=1 (default) to avoid
  // 2 cross-queue semaphore handoffs (~0.68 ms/tok on Muse-30B-IQ3_XXS) while keeping transfer_queue distinct for async H2D streaming.
  static int io_same_queue_cached = -1;
  if (io_same_queue_cached < 0) {
    const char* eq = getenv("STRATA_HRX_IO_SAME_QUEUE");
    io_same_queue_cached = (eq && eq[0] != '\0') ? (atoi(eq) != 0 ? 1 : 0) : 1;
  }
  iree_hal_queue_t* io_q = (io_same_queue_cached && rt->dispatch_queue_has_transfer)
                               ? rt->dispatch_queue
                               : rt->transfer_queue;
  uint64_t v1 = c->timeline + 1, v2 = c->timeline + 2, v3 = c->timeline + 3;
  iree_hal_semaphore_list_t s1 = {1, &c->sem, &v1}, s2 = {1, &c->sem, &v2}, s3 = {1, &c->sem, &v3};
  uint64_t accepted = c->timeline;
  const char* stage = "io_upload";
  c->io_t0 = now_us();
  iree_status_t st = iree_hal_queue_transfer(io_q, iree_hal_semaphore_list_empty(), s1, write_count, ops, NULL);
  if (iree_status_is_ok(st)) {
    accepted = v1;
    stage = "io_exec";
    st = iree_hal_queue_execute(rt->dispatch_queue, s1, s2, c->cmd,
                                iree_hal_buffer_binding_table_empty(), IREE_HAL_QUEUE_EXECUTE_FLAG_NONE);
  }
  if (iree_status_is_ok(st) && d_count > 0) {
    accepted = v2;
    stage = "io_download";
    st = iree_hal_queue_transfer(io_q, s2, s3, d_count, d_ops, NULL);
  }
  if (iree_status_is_ok(st)) {
    uint64_t done_v = (d_count > 0) ? v3 : v2;
    c->timeline = done_v;
    c->io_pending = done_v;
    return 0;
  }
  // Failed enqueue: the caller's host ranges stay borrowed until the last accepted operation retires.
  if (accepted > c->timeline) {
    iree_status_ignore(iree_hal_semaphore_wait(c->sem, accepted, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  }
  c->timeline = accepted;
  return fail_status(st, stage, err_buf, err_cap);
}

int hrx_hal_cmdbuf_submit_io(hrx_hal_runtime_t* rt, hrx_hal_cmdbuf_t* c,
                             const hrx_hal_host_write_t* writes, size_t write_count,
                             hrx_hal_buffer_t* read_buffer, void* read_dst, size_t read_size,
                             char* err_buf, size_t err_cap) {
  if (read_size > 0 && (!read_buffer || !read_dst)) {
    write_err(err_buf, err_cap, "hrx_hal_cmdbuf_submit_io: invalid argument");
    return -1;
  }
  hrx_hal_host_read_t r = {read_buffer, 0, read_dst, read_size};
  return hrx_hal_cmdbuf_submit_io_multi(rt, c, writes, write_count,
                                        read_size > 0 ? &r : NULL,
                                        read_size > 0 ? 1 : 0,
                                        err_buf, err_cap);
}

int hrx_hal_cmdbuf_execute_io_multi(hrx_hal_runtime_t* rt, hrx_hal_cmdbuf_t* c,
                                    const hrx_hal_host_write_t* writes, size_t write_count,
                                    const hrx_hal_host_read_t* reads, size_t read_count,
                                    double* out_total_us, char* err_buf, size_t err_cap) {
  int rc = hrx_hal_cmdbuf_submit_io_multi(rt, c, writes, write_count,
                                          reads, read_count, err_buf, err_cap);
  return rc != 0 ? rc : hrx_hal_cmdbuf_wait_io(rt, c, out_total_us, err_buf, err_cap);
}

int hrx_hal_cmdbuf_wait_io(hrx_hal_runtime_t* rt, hrx_hal_cmdbuf_t* c,
                           double* out_total_us, char* err_buf, size_t err_cap) {
  if (!rt || !c || !c->io_pending) {
    write_err(err_buf, err_cap, "hrx_hal_cmdbuf_wait_io: nothing in flight");
    return -1;
  }
  iree_status_t st = hrx_hal_sem_wait_hybrid(c->sem, c->io_pending);
  if (out_total_us) *out_total_us = now_us() - c->io_t0;
  if (!iree_status_is_ok(st)) return fail_status(st, "io_wait", err_buf, err_cap);
  c->io_pending = 0;
  return 0;
}

int hrx_hal_cmdbuf_execute_io(hrx_hal_runtime_t* rt, hrx_hal_cmdbuf_t* c,
                              const hrx_hal_host_write_t* writes, size_t write_count,
                              hrx_hal_buffer_t* read_buffer, void* read_dst, size_t read_size,
                              double* out_total_us, char* err_buf, size_t err_cap) {
  int rc = hrx_hal_cmdbuf_submit_io(rt, c, writes, write_count, read_buffer, read_dst, read_size, err_buf, err_cap);
  return rc != 0 ? rc : hrx_hal_cmdbuf_wait_io(rt, c, out_total_us, err_buf, err_cap);
}

void hrx_hal_cmdbuf_destroy(hrx_hal_cmdbuf_t* c) {
  if (!c) return;
  if (c->io_pending) {
    iree_status_ignore(iree_hal_semaphore_wait(c->sem, c->io_pending, iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  }
  iree_hal_semaphore_release(c->sem);
  iree_hal_command_buffer_release(c->cmd);
  free(c);
}

struct hrx_hal_sem_t {
  iree_hal_semaphore_t* handle;
};

int hrx_hal_runtime_has_distinct_transfer_queue(const hrx_hal_runtime_t* rt) {
  if (!rt || !rt->dispatch_queue || !rt->transfer_queue) return 0;
  return (rt->dispatch_queue != rt->transfer_queue) ? 1 : 0;
}

int hrx_hal_sem_create(hrx_hal_runtime_t* rt, hrx_hal_sem_t** out_sem,
                       char* err_buf, size_t err_cap) {
  if (!rt || !out_sem) {
    write_err(err_buf, err_cap, "hrx_hal_sem_create: NULL argument");
    return -1;
  }
  *out_sem = NULL;
  hrx_hal_sem_t* s = (hrx_hal_sem_t*)calloc(1, sizeof(hrx_hal_sem_t));
  if (!s) {
    write_err(err_buf, err_cap, "hrx_hal_sem_create: OOM");
    return -1;
  }
  iree_status_t st = iree_hal_semaphore_create(
      rt->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &s->handle);
  if (!iree_status_is_ok(st)) {
    free(s);
    return fail_status(st, "hrx_hal_sem_create", err_buf, err_cap);
  }
  *out_sem = s;
  return 0;
}

int hrx_hal_sem_wait(hrx_hal_sem_t* sem, uint64_t val,
                     char* err_buf, size_t err_cap) {
  if (!sem || !sem->handle) {
    write_err(err_buf, err_cap, "hrx_hal_sem_wait: NULL semaphore");
    return -1;
  }
  iree_status_t st = hrx_hal_fast_sync_io()
                         ? hrx_hal_sem_wait_hybrid(sem->handle, val)
                         : iree_hal_semaphore_wait(
                               sem->handle, val, iree_infinite_timeout(),
                               IREE_ASYNC_WAIT_FLAG_NONE);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "hrx_hal_sem_wait", err_buf, err_cap);
  }
  return 0;
}

void hrx_hal_sem_destroy(hrx_hal_sem_t* sem) {
  if (!sem) return;
  if (sem->handle) iree_hal_semaphore_release(sem->handle);
  free(sem);
}

int hrx_hal_queue_upload_batch_async(hrx_hal_runtime_t* rt,
                                     const hrx_hal_host_write_t* writes, size_t write_count,
                                     hrx_hal_sem_t* wait_sem, uint64_t wait_val,
                                     hrx_hal_sem_t* sig_sem, uint64_t sig_val,
                                     char* err_buf, size_t err_cap) {
  if (!rt || !writes || write_count == 0 || write_count > HRX_HAL_MAX_STAGING_WRITES ||
      !sig_sem || !sig_sem->handle) {
    write_err(err_buf, err_cap, "hrx_hal_queue_upload_batch_async: invalid argument");
    return -1;
  }
  iree_hal_transfer_region_t regions[HRX_HAL_MAX_STAGING_WRITES];
  iree_hal_transfer_operation_t ops[HRX_HAL_MAX_STAGING_WRITES];
  memset(regions, 0, sizeof(regions));
  memset(ops, 0, sizeof(ops));
  for (size_t i = 0; i < write_count; ++i) {
    if (!writes[i].src || writes[i].byte_size == 0 ||
        validate_buf_range(writes[i].buffer, 0, writes[i].byte_size,
                           "hrx_hal_queue_upload_batch_async", err_buf, err_cap) != 0) {
      if (!writes[i].src || writes[i].byte_size == 0) {
        write_err(err_buf, err_cap, "hrx_hal_queue_upload_batch_async: empty write");
      }
      return -1;
    }
    regions[i].row_length = writes[i].byte_size;
    regions[i].row_count = 1;
    regions[i].slice_count = 1;
    ops[i].type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD;
    ops[i].upload.source = writes[i].src;
    ops[i].upload.target_buffer = writes[i].buffer->handle;
    ops[i].upload.target_offset = 0;
    ops[i].upload.region = &regions[i];
  }
  iree_hal_semaphore_t* wait_handles[1] = {wait_sem ? wait_sem->handle : NULL};
  uint64_t wait_vals[1] = {wait_val};
  iree_hal_semaphore_list_t wait_list =
      (wait_sem && wait_sem->handle && wait_val > 0)
          ? (iree_hal_semaphore_list_t){1, wait_handles, wait_vals}
          : iree_hal_semaphore_list_empty();
  iree_hal_semaphore_list_t sig_list = {1, &sig_sem->handle, &sig_val};
  iree_status_t st = iree_hal_queue_transfer(
      rt->transfer_queue, wait_list, sig_list, write_count, ops, NULL);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "queue_upload_batch_async", err_buf, err_cap);
  }
  return 0;
}

int hrx_hal_cmdbuf_submit_async(hrx_hal_runtime_t* rt,
                                hrx_hal_cmdbuf_t* c,
                                hrx_hal_sem_t* wait_sem0, uint64_t wait_val0,
                                hrx_hal_sem_t* wait_sem1, uint64_t wait_val1,
                                hrx_hal_sem_t* sig_sem, uint64_t sig_val,
                                char* err_buf, size_t err_cap) {
  if (!rt || !c || !sig_sem || !sig_sem->handle) {
    write_err(err_buf, err_cap, "hrx_hal_cmdbuf_submit_async: invalid argument");
    return -1;
  }
  iree_hal_semaphore_t* wh[2];
  uint64_t wv[2];
  size_t wc = 0;
  if (wait_sem0 && wait_sem0->handle && wait_val0 > 0) {
    wh[wc] = wait_sem0->handle;
    wv[wc] = wait_val0;
    wc++;
  }
  if (wait_sem1 && wait_sem1->handle && wait_val1 > 0) {
    wh[wc] = wait_sem1->handle;
    wv[wc] = wait_val1;
    wc++;
  }
  iree_hal_semaphore_list_t wait_list =
      (wc > 0) ? (iree_hal_semaphore_list_t){wc, wh, wv}
               : iree_hal_semaphore_list_empty();
  iree_hal_semaphore_list_t sig_list = {1, &sig_sem->handle, &sig_val};
  iree_status_t st = iree_hal_queue_execute(
      rt->dispatch_queue, wait_list, sig_list, c->cmd,
      iree_hal_buffer_binding_table_empty(), IREE_HAL_QUEUE_EXECUTE_FLAG_NONE);
  if (!iree_status_is_ok(st)) {
    return fail_status(st, "cmdbuf_submit_async", err_buf, err_cap);
  }
  return 0;
}
