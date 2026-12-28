#ifndef STRATA_HRX_KERNEL_CACHE_H_
#define STRATA_HRX_KERNEL_CACHE_H_

#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <direct.h>
#include <process.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HRX_KCACHE_HEADER_BYTES 32u
#define HRX_KCACHE_MAX_HSACO_BYTES (64u * 1024u * 1024u)
#define HRX_KCACHE_DEFAULT_MAX_MB 512u

static inline uint64_t hrx_kcache_fnv64_update(uint64_t h, const void* data,
                                               size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  for (size_t i = 0; i < len; ++i) {
    h ^= (uint64_t)p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

static inline void hrx_kcache_put_u32_le(uint8_t* dst, uint32_t v) {
  dst[0] = (uint8_t)(v & 0xFFu);
  dst[1] = (uint8_t)((v >> 8) & 0xFFu);
  dst[2] = (uint8_t)((v >> 16) & 0xFFu);
  dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint32_t hrx_kcache_get_u32_le(const uint8_t* src) {
  return ((uint32_t)src[0]) | ((uint32_t)src[1] << 8) |
         ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
}

static inline void hrx_kcache_put_u64_le(uint8_t* dst, uint64_t v) {
  for (int i = 0; i < 8; ++i) dst[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
}

static inline uint64_t hrx_kcache_get_u64_le(const uint8_t* src) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= ((uint64_t)src[i] << (i * 8));
  return v;
}

static inline int hrx_kcache_strieq(const char* a, const char* b) {
  if (!a || !b) return 0;
  while (*a && *b) {
    if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
    ++a;
    ++b;
  }
  return (*a == '\0' && *b == '\0') ? 1 : 0;
}

static inline int hrx_kcache_is_disabled_val(const char* v) {
  if (!v || !v[0]) return 0;
  return hrx_kcache_strieq(v, "0") || hrx_kcache_strieq(v, "off") ||
         hrx_kcache_strieq(v, "none") || hrx_kcache_strieq(v, "false");
}

static inline int hrx_kcache_resolve_dir(char* out, size_t cap) {
  if (!out || cap < 16) return 0;
  out[0] = '\0';
  const char* env = getenv("STRATA_HRX_KERNEL_CACHE_DIR");
  if (env && env[0]) {
    if (hrx_kcache_is_disabled_val(env)) return 0;
    int n = snprintf(out, cap, "%s", env);
    return (n > 0 && (size_t)n < cap) ? 1 : 0;
  }
#ifdef _WIN32
  const char* base = getenv("LOCALAPPDATA");
  if (!base || !base[0]) base = getenv("TEMP");
  if (!base || !base[0]) return 0;
  int n = snprintf(out, cap, "%s\\strata-hrx-loom\\kernels", base);
  return (n > 0 && (size_t)n < cap) ? 1 : 0;
#else
  const char* xdg = getenv("XDG_CACHE_HOME");
  if (xdg && xdg[0]) {
    int n = snprintf(out, cap, "%s/strata-hrx-loom/kernels", xdg);
    return (n > 0 && (size_t)n < cap) ? 1 : 0;
  }
  const char* home = getenv("HOME");
  if (!home || !home[0]) return 0;
  int n = snprintf(out, cap, "%s/.cache/strata-hrx-loom/kernels", home);
  return (n > 0 && (size_t)n < cap) ? 1 : 0;
#endif
}

static inline int hrx_kcache_mkdir_single(const char* dir) {
#ifdef _WIN32
  if (_mkdir(dir) == 0 || errno == EEXIST) return 0;
  return -1;
#else
  if (mkdir(dir, 0700) == 0 || errno == EEXIST) return 0;
  return -1;
#endif
}

static inline int hrx_kcache_mkdir_p(const char* dir) {
  if (!dir || !dir[0]) return -1;
  char tmp[1024];
  size_t len = strlen(dir);
  if (len == 0 || len >= sizeof(tmp)) return -1;
  memcpy(tmp, dir, len + 1);
  while (len > 1 && (tmp[len - 1] == '/' || tmp[len - 1] == '\\')) {
    tmp[len - 1] = '\0';
    --len;
  }
  size_t start = 1;
#ifdef _WIN32
  if (len >= 3 && tmp[1] == ':' && (tmp[2] == '\\' || tmp[2] == '/')) start = 3;
#endif
  for (size_t i = start; i < len; ++i) {
    if (tmp[i] == '/' || tmp[i] == '\\') {
      char saved = tmp[i];
      tmp[i] = '\0';
      if (tmp[0] != '\0') (void)hrx_kcache_mkdir_single(tmp);
      tmp[i] = saved;
    }
  }
  return hrx_kcache_mkdir_single(tmp);
}

static inline void hrx_kcache_file_fingerprint(const char* path, char* out, size_t cap) {
  if (!out || cap == 0) return;
  out[0] = '\0';
  if (!path || !path[0]) {
    snprintf(out, cap, "none");
    return;
  }
#ifdef _WIN32
  struct _stat64 st;
  if (_stat64(path, &st) == 0) {
    snprintf(out, cap, "%llu:%lld",
             (unsigned long long)st.st_size, (long long)st.st_mtime);
    return;
  }
#else
  struct stat st;
  if (stat(path, &st) == 0) {
    snprintf(out, cap, "%llu:%lld",
             (unsigned long long)st.st_size, (long long)st.st_mtime);
    return;
  }
#endif
  snprintf(out, cap, "unstat");
}

static inline void hrx_kcache_make_key(const char* version,
                                       const char* target_key,
                                       const char* kernel_symbol,
                                       const char* config_text,
                                       const uint8_t* src_bytes, size_t src_len,
                                       char* out_hex, size_t out_cap) {
  static const uint8_t sep = 0x1Fu;
  const char* ver = (version && version[0]) ? version : "0.0.0";
  const char* tgt = target_key ? target_key : "";
  const char* sym = kernel_symbol ? kernel_symbol : "";
  if (sym[0] == '@') ++sym;
  const char* cfg = config_text ? config_text : "";
  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 0x9E3779B97F4A7C15ULL;

  h1 = hrx_kcache_fnv64_update(h1, "HRXKC002", 8);
  h1 = hrx_kcache_fnv64_update(h1, ver, strlen(ver));
  h1 = hrx_kcache_fnv64_update(h1, &sep, 1);
  h1 = hrx_kcache_fnv64_update(h1, tgt, strlen(tgt));
  h1 = hrx_kcache_fnv64_update(h1, &sep, 1);
  h1 = hrx_kcache_fnv64_update(h1, sym, strlen(sym));
  h1 = hrx_kcache_fnv64_update(h1, &sep, 1);
  h1 = hrx_kcache_fnv64_update(h1, cfg, strlen(cfg));
  h1 = hrx_kcache_fnv64_update(h1, &sep, 1);
  if (src_bytes && src_len > 0) {
    h1 = hrx_kcache_fnv64_update(h1, src_bytes, src_len);
  }

  h2 = hrx_kcache_fnv64_update(h2, sym, strlen(sym));
  h2 = hrx_kcache_fnv64_update(h2, &sep, 1);
  if (src_bytes && src_len > 0) {
    h2 = hrx_kcache_fnv64_update(h2, src_bytes, src_len);
  }
  h2 = hrx_kcache_fnv64_update(h2, &sep, 1);
  h2 = hrx_kcache_fnv64_update(h2, cfg, strlen(cfg));
  h2 = hrx_kcache_fnv64_update(h2, &sep, 1);
  h2 = hrx_kcache_fnv64_update(h2, tgt, strlen(tgt));
  h2 = hrx_kcache_fnv64_update(h2, &sep, 1);
  h2 = hrx_kcache_fnv64_update(h2, ver, strlen(ver));

  uint8_t len_le[8];
  hrx_kcache_put_u64_le(len_le, (uint64_t)src_len);
  h1 = hrx_kcache_fnv64_update(h1, len_le, 8);
  h2 = hrx_kcache_fnv64_update(h2, len_le, 8);

  if (out_hex && out_cap >= 33) {
    snprintf(out_hex, out_cap, "%016llx%016llx",
             (unsigned long long)h1, (unsigned long long)h2);
  }
}

static inline int hrx_kcache_build_path(const char* dir, const char* key_hex,
                                        char* out, size_t cap) {
  if (!dir || !dir[0] || !key_hex || !key_hex[0] || !out || cap == 0) return -1;
  size_t dlen = strlen(dir);
  char slash = (dir[dlen - 1] == '/' || dir[dlen - 1] == '\\') ? '\0' :
#ifdef _WIN32
               '\\';
#else
               '/';
#endif
  int n = slash ? snprintf(out, cap, "%s%ck_%s.hrxkc", dir, slash, key_hex)
                : snprintf(out, cap, "%sk_%s.hrxkc", dir, key_hex);
  return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static inline int hrx_kcache_read(const char* path, uint32_t* out_gx,
                                  uint32_t* out_gy, uint32_t* out_gz,
                                  uint8_t** out_hsaco, size_t* out_hsaco_size) {
  if (!path || !out_gx || !out_gy || !out_gz || !out_hsaco || !out_hsaco_size) {
    return -1;
  }
  *out_hsaco = NULL;
  *out_hsaco_size = 0;

  FILE* f = fopen(path, "rb");
  if (!f) return -1;
  uint64_t file_size = 0;
#ifdef _WIN32
  struct _stat64 st;
  if (_fstat64(_fileno(f), &st) != 0 ||
      st.st_size <= (int64_t)HRX_KCACHE_HEADER_BYTES ||
      (uint64_t)st.st_size > (uint64_t)HRX_KCACHE_HEADER_BYTES + (uint64_t)HRX_KCACHE_MAX_HSACO_BYTES) {
    fclose(f);
    return -1;
  }
  file_size = (uint64_t)st.st_size;
#else
  struct stat st;
  if (fstat(fileno(f), &st) != 0 ||
      st.st_size <= (off_t)HRX_KCACHE_HEADER_BYTES ||
      (uint64_t)st.st_size > (uint64_t)HRX_KCACHE_HEADER_BYTES + (uint64_t)HRX_KCACHE_MAX_HSACO_BYTES) {
    fclose(f);
    return -1;
  }
  file_size = (uint64_t)st.st_size;
#endif
  uint8_t* raw = (uint8_t*)malloc((size_t)file_size);
  if (!raw) {
    fclose(f);
    return -1;
  }
  size_t got = fread(raw, 1, (size_t)file_size, f);
  fclose(f);
  if (got != (size_t)file_size) {
    free(raw);
    return -1;
  }
  if (memcmp(raw, "HRXKC002", 8) != 0) {
    free(raw);
    return -1;
  }
  uint32_t gx = hrx_kcache_get_u32_le(raw + 8);
  uint32_t gy = hrx_kcache_get_u32_le(raw + 12);
  uint32_t gz = hrx_kcache_get_u32_le(raw + 16);
  uint32_t sz = hrx_kcache_get_u32_le(raw + 20);
  uint64_t expected_fnv = hrx_kcache_get_u64_le(raw + 24);
  if (gx == 0 || gy == 0 || gz == 0 ||
      gx > 65535u || gy > 65535u || gz > 65535u ||
      sz == 0 || sz > HRX_KCACHE_MAX_HSACO_BYTES ||
      (uint64_t)sz + HRX_KCACHE_HEADER_BYTES != file_size) {
    free(raw);
    return -1;
  }
  uint64_t actual_fnv = hrx_kcache_fnv64_update(14695981039346656037ULL, raw, 24);
  actual_fnv = hrx_kcache_fnv64_update(actual_fnv, raw + HRX_KCACHE_HEADER_BYTES, sz);
  if (actual_fnv != expected_fnv) {
    free(raw);
    return -1;
  }
  memmove(raw, raw + HRX_KCACHE_HEADER_BYTES, sz);
  *out_gx = gx;
  *out_gy = gy;
  *out_gz = gz;
  *out_hsaco = raw;
  *out_hsaco_size = sz;
  return 0;
}

static inline int hrx_kcache_cleanup_stale_tmp(const char* dir) {
  if (!dir || !dir[0]) return 0;
  int removed = 0;
  size_t dlen = strlen(dir);
#ifdef _WIN32
  char pat[1080];
  int pn = (dir[dlen - 1] == '\\' || dir[dlen - 1] == '/')
               ? snprintf(pat, sizeof(pat), "%s*.tmp", dir)
               : snprintf(pat, sizeof(pat), "%s\\*.tmp", dir);
  if (pn <= 0 || (size_t)pn >= sizeof(pat)) return 0;
  WIN32_FIND_DATAA fd;
  HANDLE h = FindFirstFileA(pat, &fd);
  if (h == INVALID_HANDLE_VALUE) return 0;
  FILETIME now_ft;
  GetSystemTimeAsFileTime(&now_ft);
  uint64_t now_100ns = ((uint64_t)now_ft.dwHighDateTime << 32) | (uint64_t)now_ft.dwLowDateTime;
  const uint64_t stale_100ns = 300ULL * 10000000ULL;
  do {
    if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
    uint64_t mtime_100ns = ((uint64_t)fd.ftLastWriteTime.dwHighDateTime << 32) | (uint64_t)fd.ftLastWriteTime.dwLowDateTime;
    if (mtime_100ns >= now_100ns || (now_100ns - mtime_100ns) < stale_100ns) continue;
    char full[1100];
    int fn = (dir[dlen - 1] == '\\' || dir[dlen - 1] == '/')
                 ? snprintf(full, sizeof(full), "%s%s", dir, fd.cFileName)
                 : snprintf(full, sizeof(full), "%s\\%s", dir, fd.cFileName);
    if (fn > 0 && (size_t)fn < sizeof(full) && remove(full) == 0) ++removed;
  } while (FindNextFileA(h, &fd));
  FindClose(h);
#else
  DIR* d = opendir(dir);
  if (!d) return 0;
  time_t now_t = time(NULL);
  struct dirent* ent;
  while ((ent = readdir(d)) != NULL) {
    size_t nlen = strlen(ent->d_name);
    if (nlen < 5 || strcmp(ent->d_name + nlen - 4, ".tmp") != 0) continue;
    char full[1100];
    int fn = (dir[dlen - 1] == '/')
                 ? snprintf(full, sizeof(full), "%s%s", dir, ent->d_name)
                 : snprintf(full, sizeof(full), "%s/%s", dir, ent->d_name);
    if (fn <= 0 || (size_t)fn >= sizeof(full)) continue;
    struct stat st;
    if (lstat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;
    if (now_t > 0 && (st.st_mtime >= now_t || (now_t - st.st_mtime) < 300)) continue;
    if (remove(full) == 0) ++removed;
  }
  closedir(d);
#endif
  return removed;
}

typedef struct hrx_kcache_entry_meta_t {
  char path[1100];
  uint64_t size;
  uint64_t mtime;
} hrx_kcache_entry_meta_t;

static inline int hrx_kcache_cmp_mtime_asc(const void* a, const void* b) {
  const hrx_kcache_entry_meta_t* ea = (const hrx_kcache_entry_meta_t*)a;
  const hrx_kcache_entry_meta_t* eb = (const hrx_kcache_entry_meta_t*)b;
  if (ea->mtime < eb->mtime) return -1;
  if (ea->mtime > eb->mtime) return 1;
  return strcmp(ea->path, eb->path);
}

// Prune oldest *.hrxkc entries in |dir| until total bytes <= |max_bytes|.
// Returns the number of removed files; max_bytes == 0 disables pruning.
static inline int hrx_kcache_prune_dir(const char* dir, uint64_t max_bytes) {
  if (!dir || !dir[0] || max_bytes == 0) return 0;
  size_t dlen = strlen(dir);
  hrx_kcache_entry_meta_t* entries = NULL;
  size_t count = 0, cap = 0;
  uint64_t total = 0;
#ifdef _WIN32
  char pat[1080];
  int pn = (dir[dlen - 1] == '\\' || dir[dlen - 1] == '/')
               ? snprintf(pat, sizeof(pat), "%s*.hrxkc", dir)
               : snprintf(pat, sizeof(pat), "%s\\*.hrxkc", dir);
  if (pn <= 0 || (size_t)pn >= sizeof(pat)) return 0;
  WIN32_FIND_DATAA fd;
  HANDLE h = FindFirstFileA(pat, &fd);
  if (h == INVALID_HANDLE_VALUE) return 0;
  do {
    if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
    char full[1100];
    int fn = (dir[dlen - 1] == '\\' || dir[dlen - 1] == '/')
                 ? snprintf(full, sizeof(full), "%s%s", dir, fd.cFileName)
                 : snprintf(full, sizeof(full), "%s\\%s", dir, fd.cFileName);
    if (fn <= 0 || (size_t)fn >= sizeof(full)) continue;
    if (count == cap) {
      size_t ncap = cap ? cap * 2 : 64;
      hrx_kcache_entry_meta_t* ne = (hrx_kcache_entry_meta_t*)realloc(entries, ncap * sizeof(*entries));
      if (!ne) break;
      entries = ne;
      cap = ncap;
    }
    memcpy(entries[count].path, full, (size_t)fn + 1);
    entries[count].size = ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;
    entries[count].mtime = ((uint64_t)fd.ftLastWriteTime.dwHighDateTime << 32) | (uint64_t)fd.ftLastWriteTime.dwLowDateTime;
    total += entries[count].size;
    ++count;
  } while (FindNextFileA(h, &fd));
  FindClose(h);
#else
  DIR* d = opendir(dir);
  if (!d) return 0;
  struct dirent* ent;
  while ((ent = readdir(d)) != NULL) {
    size_t nlen = strlen(ent->d_name);
    if (nlen < 7 || strcmp(ent->d_name + nlen - 6, ".hrxkc") != 0) continue;
    char full[1100];
    int fn = (dir[dlen - 1] == '/')
                 ? snprintf(full, sizeof(full), "%s%s", dir, ent->d_name)
                 : snprintf(full, sizeof(full), "%s/%s", dir, ent->d_name);
    if (fn <= 0 || (size_t)fn >= sizeof(full)) continue;
    struct stat st;
    if (stat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;
    if (count == cap) {
      size_t ncap = cap ? cap * 2 : 64;
      hrx_kcache_entry_meta_t* ne = (hrx_kcache_entry_meta_t*)realloc(entries, ncap * sizeof(*entries));
      if (!ne) break;
      entries = ne;
      cap = ncap;
    }
    memcpy(entries[count].path, full, (size_t)fn + 1);
    entries[count].size = (uint64_t)st.st_size;
    entries[count].mtime = (uint64_t)st.st_mtime;
    total += entries[count].size;
    ++count;
  }
  closedir(d);
#endif
  int removed = 0;
  if (total > max_bytes && count > 0) {
    qsort(entries, count, sizeof(*entries), hrx_kcache_cmp_mtime_asc);
    for (size_t i = 0; i < count && total > max_bytes; ++i) {
      if (remove(entries[i].path) == 0) {
        total = (total >= entries[i].size) ? (total - entries[i].size) : 0;
        ++removed;
      }
    }
  }
  free(entries);
  return removed;
}

static inline int hrx_kcache_write_atomic_no_mkdir(const char* path,
                                                   uint32_t gx, uint32_t gy,
                                                   uint32_t gz,
                                                   const uint8_t* hsaco,
                                                   size_t hsaco_size) {
  if (!path || !hsaco || hsaco_size == 0 ||
      hsaco_size > HRX_KCACHE_MAX_HSACO_BYTES ||
      gx == 0 || gy == 0 || gz == 0 ||
      gx > 65535u || gy > 65535u || gz > 65535u) {
    errno = EINVAL;
    return -1;
  }

#ifdef _WIN32
  static volatile LONG s_tmp_seq = 0;
  unsigned long pid_val = (unsigned long)_getpid();
  unsigned long seq_val = (unsigned long)InterlockedIncrement(&s_tmp_seq);
#else
  static unsigned long s_tmp_seq = 0;
  unsigned long pid_val = (unsigned long)getpid();
  unsigned long seq_val = __atomic_add_fetch(&s_tmp_seq, 1UL, __ATOMIC_RELAXED);
#endif
  char tmp_path[1100];
  int tn = snprintf(tmp_path, sizeof(tmp_path), "%s.%lu.%lu.tmp", path, pid_val, seq_val);
  if (tn <= 0 || (size_t)tn >= sizeof(tmp_path)) {
    errno = EINVAL;
    return -1;
  }

  uint8_t hdr[HRX_KCACHE_HEADER_BYTES];
  memcpy(hdr, "HRXKC002", 8);
  hrx_kcache_put_u32_le(hdr + 8, gx);
  hrx_kcache_put_u32_le(hdr + 12, gy);
  hrx_kcache_put_u32_le(hdr + 16, gz);
  hrx_kcache_put_u32_le(hdr + 20, (uint32_t)hsaco_size);
  uint64_t fnv = hrx_kcache_fnv64_update(14695981039346656037ULL, hdr, 24);
  fnv = hrx_kcache_fnv64_update(fnv, hsaco, hsaco_size);
  hrx_kcache_put_u64_le(hdr + 24, fnv);

#ifdef _WIN32
  FILE* f = fopen(tmp_path, "wb");
#else
  int tfd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  FILE* f = (tfd >= 0) ? fdopen(tfd, "wb") : NULL;
  if (tfd >= 0 && !f) {
    int e = errno;
    close(tfd);
    remove(tmp_path);
    errno = e;
  }
#endif
  if (!f) return -1;
  size_t w1 = fwrite(hdr, 1, sizeof(hdr), f);
  size_t w2 = fwrite(hsaco, 1, hsaco_size, f);
  int ok = (w1 == sizeof(hdr) && w2 == hsaco_size && fflush(f) == 0);
  int saved_errno = ok ? 0 : errno;
  if (fclose(f) != 0 && ok) {
    ok = 0;
    saved_errno = errno;
  }
  if (!ok) {
    remove(tmp_path);
    errno = saved_errno;
    return -1;
  }
#ifdef _WIN32
  if (!MoveFileExA(tmp_path, path, MOVEFILE_REPLACE_EXISTING)) {
    DWORD gle = GetLastError();
    saved_errno = (gle == ERROR_PATH_NOT_FOUND || gle == ERROR_FILE_NOT_FOUND) ? ENOENT : EIO;
    remove(tmp_path);
    errno = saved_errno;
    return -1;
  }
#else
  if (rename(tmp_path, path) != 0) {
    saved_errno = errno;
    remove(tmp_path);
    errno = saved_errno;
    return -1;
  }
#endif
  return 0;
}

static inline int hrx_kcache_write_atomic(const char* dir, const char* path,
                                          uint32_t gx, uint32_t gy, uint32_t gz,
                                          const uint8_t* hsaco,
                                          size_t hsaco_size) {
  if (!dir || !path || !hsaco || hsaco_size == 0 ||
      hsaco_size > HRX_KCACHE_MAX_HSACO_BYTES ||
      gx == 0 || gy == 0 || gz == 0 ||
      gx > 65535u || gy > 65535u || gz > 65535u) {
    return -1;
  }
  if (hrx_kcache_mkdir_p(dir) != 0) return -1;
  return hrx_kcache_write_atomic_no_mkdir(path, gx, gy, gz, hsaco, hsaco_size);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // STRATA_HRX_KERNEL_CACHE_H_
