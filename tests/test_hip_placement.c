#include "h3_gpu.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

enum { CHUNKS_MAX = 512 };

/* Fill device memory down to the weight reserve (capped at half the card)
 * with 1 GiB device tensors; the first one that does not fit must land in
 * pinned host memory and show up in h3_gpu_placement_stats. */
int main(void) {
    setenv("H3_DEVICE_WEIGHT_RESERVE_GIB", "1048576", 1);
    char error[256];
    h3_gpu *gpu = h3_gpu_create("kernels/h3_kernels.hip", error,
                                sizeof(error));
    CHECK(gpu != NULL);
    h3_gpu_placement before, after;
    h3_gpu_placement_stats(&before);
    const size_t chunk = (size_t)1 << 29; /* BF16 elements: 1 GiB */
    h3_gpu_tensor *tensors[CHUNKS_MAX] = {0};
    int count = 0;
    for (; count < CHUNKS_MAX; count++) {
        tensors[count] = h3_gpu_tensor_new_bf16_device(gpu, chunk);
        CHECK(tensors[count] != NULL);
        h3_gpu_placement_stats(&after);
        if (after.fallback_tensors > before.fallback_tensors) break;
    }
    CHECK(count < CHUNKS_MAX);
    CHECK(after.fallback_tensors == before.fallback_tensors + 1);
    CHECK(after.fallback_bytes - before.fallback_bytes == chunk * 2);
    CHECK(after.device_bytes - before.device_bytes == (uint64_t)count *
          chunk * 2);
    printf("placement: %d GiB on device, 1 GiB fell back to host\n", count);
    for (int index = 0; index <= count; index++)
        h3_gpu_tensor_free(tensors[index]);
    h3_gpu_free(gpu);
    printf("h3_hip_placement_smoke: ok\n");
    return 0;
}
