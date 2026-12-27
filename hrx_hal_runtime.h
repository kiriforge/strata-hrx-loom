#ifndef STRATA_HRX_HAL_RUNTIME_H_
#define STRATA_HRX_HAL_RUNTIME_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hrx_hal_runtime_t hrx_hal_runtime_t;
typedef struct hrx_hal_kernel_t hrx_hal_kernel_t;
typedef struct hrx_hal_buffer_t hrx_hal_buffer_t;
typedef struct hrx_hal_cmdbuf_t hrx_hal_cmdbuf_t;

typedef struct hrx_hal_dispatch_desc_t {
  hrx_hal_kernel_t* kernel;
  hrx_hal_buffer_t* const* buffers;
  size_t buffer_count;
  uint32_t grid_x;
  uint32_t grid_y;
  uint32_t grid_z;
  int barrier_after;
} hrx_hal_dispatch_desc_t;

int hrx_hal_runtime_create(const char* device_uri,
                           hrx_hal_runtime_t** out_rt,
                           char* err_buf, size_t err_cap);
void hrx_hal_runtime_destroy(hrx_hal_runtime_t* rt);

int hrx_hal_kernel_jit(hrx_hal_runtime_t* rt,
                       const char* loom_path,
                       const char* config_text,
                       const char* kernel_symbol,
                       hrx_hal_kernel_t** out_kernel,
                       double* out_parse_ms,
                       double* out_compile_ms,
                       double* out_load_ms,
                       size_t* out_hsaco_bytes,
                       char* err_buf, size_t err_cap);
void hrx_hal_kernel_destroy(hrx_hal_kernel_t* kernel);

int hrx_hal_buffer_create(hrx_hal_runtime_t* rt, size_t byte_size,
                          hrx_hal_buffer_t** out_buf,
                          char* err_buf, size_t err_cap);
// Allocate a host-visible, device-accessible spill buffer (GTT / system RAM).
// Returns non-zero if unsupported or allocation fails so callers can fall back to DMA staging.
int hrx_hal_buffer_create_spill(hrx_hal_runtime_t* rt, size_t byte_size,
                                hrx_hal_buffer_t** out_buf,
                                char* err_buf, size_t err_cap);
// Query device VRAM total/available bytes (0 if unavailable). Returns 0 on call success.
int hrx_hal_query_vram_info(hrx_hal_runtime_t* rt,
                            uint64_t* out_total, uint64_t* out_avail,
                            char* err_buf, size_t err_cap);
// Returns non-zero if the last hrx_hal_query_vram_info() measured other processes'
// Dedicated VRAM via OS telemetry (e.g. Win32 PDH), and writes that estimate if requested.
int hrx_hal_last_vram_other_used(uint64_t* out_other_bytes);
// Return non-zero if the selected HAL executable target key belongs to the gfx12 (RDNA4) family.
int hrx_hal_runtime_is_gfx12(const hrx_hal_runtime_t* rt);
// Copy the selected HAL executable target key into out_buf (empty string if unavailable).
void hrx_hal_runtime_target_key(const hrx_hal_runtime_t* rt, char* out_buf, size_t out_cap);
int hrx_hal_buffer_upload(hrx_hal_runtime_t* rt, hrx_hal_buffer_t* buf,
                          const void* src, size_t byte_size,
                          char* err_buf, size_t err_cap);
int hrx_hal_buffer_upload_slice(hrx_hal_runtime_t* rt, hrx_hal_buffer_t* buf,
                                size_t dst_offset, const void* src,
                                size_t byte_size,
                                char* err_buf, size_t err_cap);
int hrx_hal_buffer_copy_slice(hrx_hal_runtime_t* rt,
                              hrx_hal_buffer_t* dst,
                              size_t dst_offset,
                              hrx_hal_buffer_t* src,
                              size_t src_offset,
                              size_t byte_size,
                              char* err_buf,
                              size_t err_cap);
typedef struct hrx_hal_copy_slice_t {
  hrx_hal_buffer_t* dst;
  size_t dst_offset;
  hrx_hal_buffer_t* src;
  size_t src_offset;
  size_t byte_size;
} hrx_hal_copy_slice_t;
int hrx_hal_buffer_copy_slices_batch(hrx_hal_runtime_t* rt,
                                     const hrx_hal_copy_slice_t* copies,
                                     size_t count,
                                     char* err_buf,
                                     size_t err_cap);
int hrx_hal_buffer_download(hrx_hal_runtime_t* rt, hrx_hal_buffer_t* buf,
                            void* dst, size_t byte_size,
                            char* err_buf, size_t err_cap);
void hrx_hal_buffer_destroy(hrx_hal_buffer_t* buf);

int hrx_hal_run_sync_sequence(hrx_hal_runtime_t* rt,
                              const hrx_hal_dispatch_desc_t* dispatches,
                              size_t count,
                              double* out_elapsed_us,
                              char* err_buf, size_t err_cap);

int hrx_hal_run_command_buffer(hrx_hal_runtime_t* rt,
                               const hrx_hal_dispatch_desc_t* dispatches,
                               size_t count,
                               int insert_barriers,
                               double* out_record_us,
                               double* out_exec_us,
                               char* err_buf, size_t err_cap);
int hrx_hal_run_command_buffer_iter(hrx_hal_runtime_t* rt,
                                    const hrx_hal_dispatch_desc_t* dispatches,
                                    size_t count,
                                    int insert_barriers,
                                    int warmup_iters,
                                    int bench_iters,
                                    double* out_p50_exec_us,
                                    double* out_min_exec_us,
                                    double* out_record_us,
                                    char* err_buf, size_t err_cap);

// Reusable pre-recorded command buffer for zero-record-overhead decode loop
int hrx_hal_cmdbuf_create(hrx_hal_runtime_t* rt,
                          const hrx_hal_dispatch_desc_t* dispatches,
                          size_t count,
                          int insert_barriers,
                          hrx_hal_cmdbuf_t** out_cmd,
                          double* out_record_us,
                          char* err_buf, size_t err_cap);
int hrx_hal_cmdbuf_execute(hrx_hal_runtime_t* rt,
                           hrx_hal_cmdbuf_t* cmd,
                           double* out_exec_us,
                           char* err_buf, size_t err_cap);
// Upload |writes|, execute |cmd| and download |read_size| bytes of |read_buffer| as one semaphore-chained submission.
// submit_io returns as soon as the chain is queued; wait_io blocks until it retired. In between, the host ranges
// (sources and |read_dst|) are borrowed and |cmd| must not be submitted again. After a failed submit_io nothing is in
// flight and wait_io must not be called. |out_total_us| covers submit to end of wait. execute_io = submit_io + wait_io.
typedef struct hrx_hal_host_write_t {
  hrx_hal_buffer_t* buffer;
  const void* src;
  size_t byte_size;
} hrx_hal_host_write_t;
#define HRX_HAL_MAX_HOST_WRITES 4
typedef struct hrx_hal_host_read_t {
  hrx_hal_buffer_t* buffer;
  size_t src_offset;
  void* dst;
  size_t byte_size;
} hrx_hal_host_read_t;
#define HRX_HAL_MAX_HOST_READS 4

int hrx_hal_buffers_download_batch(hrx_hal_runtime_t* rt,
                                   const hrx_hal_host_read_t* reads,
                                   size_t read_count,
                                   char* err_buf, size_t err_cap);

int hrx_hal_cmdbuf_submit_io_multi(hrx_hal_runtime_t* rt,
                                   hrx_hal_cmdbuf_t* cmd,
                                   const hrx_hal_host_write_t* writes, size_t write_count,
                                   const hrx_hal_host_read_t* reads, size_t read_count,
                                   char* err_buf, size_t err_cap);

int hrx_hal_cmdbuf_execute_io_multi(hrx_hal_runtime_t* rt,
                                    hrx_hal_cmdbuf_t* cmd,
                                    const hrx_hal_host_write_t* writes, size_t write_count,
                                    const hrx_hal_host_read_t* reads, size_t read_count,
                                    double* out_total_us,
                                    char* err_buf, size_t err_cap);

int hrx_hal_cmdbuf_submit_io(hrx_hal_runtime_t* rt,
                             hrx_hal_cmdbuf_t* cmd,
                             const hrx_hal_host_write_t* writes, size_t write_count,
                             hrx_hal_buffer_t* read_buffer, void* read_dst, size_t read_size,
                             char* err_buf, size_t err_cap);
int hrx_hal_cmdbuf_wait_io(hrx_hal_runtime_t* rt,
                           hrx_hal_cmdbuf_t* cmd,
                           double* out_total_us,
                           char* err_buf, size_t err_cap);
int hrx_hal_cmdbuf_execute_io(hrx_hal_runtime_t* rt,
                              hrx_hal_cmdbuf_t* cmd,
                              const hrx_hal_host_write_t* writes, size_t write_count,
                              hrx_hal_buffer_t* read_buffer, void* read_dst, size_t read_size,
                              double* out_total_us,
                              char* err_buf, size_t err_cap);
void hrx_hal_cmdbuf_destroy(hrx_hal_cmdbuf_t* cmd);

// Reusable timeline semaphore & asynchronous batch staging pipeline API.
typedef struct hrx_hal_sem_t hrx_hal_sem_t;
#define HRX_HAL_MAX_STAGING_WRITES 16
int hrx_hal_runtime_has_distinct_transfer_queue(const hrx_hal_runtime_t* rt);
int hrx_hal_sem_create(hrx_hal_runtime_t* rt, hrx_hal_sem_t** out_sem,
                       char* err_buf, size_t err_cap);
int hrx_hal_sem_wait(hrx_hal_sem_t* sem, uint64_t val,
                     char* err_buf, size_t err_cap);
void hrx_hal_sem_destroy(hrx_hal_sem_t* sem);
int hrx_hal_queue_upload_batch_async(hrx_hal_runtime_t* rt,
                                     const hrx_hal_host_write_t* writes, size_t write_count,
                                     hrx_hal_sem_t* wait_sem, uint64_t wait_val,
                                     hrx_hal_sem_t* sig_sem, uint64_t sig_val,
                                     char* err_buf, size_t err_cap);
int hrx_hal_cmdbuf_submit_async(hrx_hal_runtime_t* rt,
                                hrx_hal_cmdbuf_t* cmd,
                                hrx_hal_sem_t* wait_sem0, uint64_t wait_val0,
                                hrx_hal_sem_t* wait_sem1, uint64_t wait_val1,
                                hrx_hal_sem_t* sig_sem, uint64_t sig_val,
                                char* err_buf, size_t err_cap);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // STRATA_HRX_HAL_RUNTIME_H_
