#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include <cuda_runtime.h>

#define MAX_LINE 4096
#define FEATURES 4              // [distance, amount, passengers, hour]
#define K 6                     // 6 clusters
#define MAX_ITER 20

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = call;                                            \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));          \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)


int get_hour(const char *dt) {
    if (!dt || strlen(dt) < 13) return -1;
    return atoi(dt + 11);
}



__global__ void assign_clusters_kernel(
    const double *points,       // global memory
    const double *centroids,    // global memory
    int *assignments,           // output: cluster index for each point
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // global thread ID
    if (idx >= n) return;

 
    __shared__ double c_shared[K * FEATURES];

    
    for (int t = threadIdx.x; t < K * FEATURES; t += blockDim.x)
        c_shared[t] = centroids[t];

    __syncthreads();
  
    const double *p = &points[idx * FEATURES];

    double best = 1e30;
    int best_k = 0;

    #pragma unroll
    for (int k = 0; k < K; k++) {
        double sum = 0.0;

        #pragma unroll
        for (int f = 0; f < FEATURES; f++) {
            double diff = p[f] - c_shared[k * FEATURES + f];
            sum += diff * diff;         // squared Euclidean distance
        }

        double d = sqrt(sum);

        if (d < best) {                 // keep closest centroid
            best = d;
            best_k = k;
        }
    }

    assignments[idx] = best_k;          // write result to global memory
}


__global__ void compute_sums_kernel(
    const double *points,
    const int *assignments,
    double *global_sums,        // final cluster sums (global memory)
    int *global_counts,         // final cluster counts
    int n
) {
    __shared__ double local_sums[K * FEATURES]; 
    __shared__ int local_counts[K];

    for (int t = threadIdx.x; t < K * FEATURES; t += blockDim.x)
        local_sums[t] = 0.0;

    for (int t = threadIdx.x; t < K; t += blockDim.x)
        local_counts[t] = 0;

    __syncthreads();
   
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        int c = assignments[idx];                
        const double *p = &points[idx * FEATURES];

        for (int f = 0; f < FEATURES; f++)
            atomicAdd(&local_sums[c * FEATURES + f], p[f]);

        atomicAdd(&local_counts[c], 1);
    }

    __syncthreads();
  
    for (int t = threadIdx.x; t < K * FEATURES; t += blockDim.x)
        atomicAdd(&global_sums[t], local_sums[t]);

    for (int t = threadIdx.x; t < K; t += blockDim.x)
        atomicAdd(&global_counts[t], local_counts[t]);
}



int main(int argc, char *argv[]) {

    if (argc < 2) {
        printf("Usage: %s taxi.csv\n", argv[0]);
        return 1;
    }

    time_t wall_start = time(NULL);     // wall clock measurement


    clock_t load_start = clock();
    FILE *fp = fopen(argv[1], "r");
    if (!fp) { perror("fopen"); return 1; }

    char line[MAX_LINE];
    fgets(line, MAX_LINE, fp); // skip header

    int capacity = 500000;
    int n = 0;

    double (*points)[FEATURES] = (double (*)[FEATURES])
                                 malloc(capacity * sizeof(*points));
    int *cluster = (int*) malloc(capacity * sizeof(int));

    while (fgets(line, MAX_LINE, fp)) {
        char *tok;
        double distn = -1, amount = -1, passengers = -1;
        char datetime[64] = {0};
        int col = 0;

        tok = strtok(line, ",");
        while (tok) {
            if (col == 1) strncpy(datetime, tok, 63);
            else if (col == 3) passengers = atof(tok);
            else if (col == 4) distn = atof(tok);
            else if (col == 16) amount = atof(tok);
            tok = strtok(NULL, ",");
            col++;
        }

        if (distn < 0 || amount < 0 || passengers < 0) continue;

        int hour = get_hour(datetime);
        if (hour < 0) continue;

        if (n >= capacity) {
            capacity *= 2;
            points = (double (*)[FEATURES])
                     realloc(points, capacity * sizeof(*points));
            cluster = (int*) realloc(cluster, capacity * sizeof(int));
        }

        points[n][0] = distn;
        points[n][1] = amount;
        points[n][2] = passengers;
        points[n][3] = hour;
        n++;
    }

    fclose(fp);

    double load_time =
        (double)(clock() - load_start) / CLOCKS_PER_SEC;

    printf("Loaded %d rows.\n", n);
    printf("Data loading time: %.4f seconds.\n\n", load_time);

    double centroids[K][FEATURES];
    srand(time(NULL));

    for (int k = 0; k < K; k++) {
        int idx = rand() % n;
        for (int f = 0; f < FEATURES; f++)
            centroids[k][f] = points[idx][f];
    }


    size_t points_size = (size_t)n * FEATURES * sizeof(double);
    size_t centroids_size = K * FEATURES * sizeof(double);

    double *d_points, *d_centroids, *d_sums;
    int *d_assignments, *d_counts;

    CUDA_CHECK(cudaMalloc(&d_points, points_size));
    CUDA_CHECK(cudaMalloc(&d_centroids, centroids_size));
    CUDA_CHECK(cudaMalloc(&d_assignments, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sums, centroids_size));
    CUDA_CHECK(cudaMalloc(&d_counts, K * sizeof(int)));

    // Copy points once (never changes)
    CUDA_CHECK(cudaMemcpy(d_points, points, points_size,
                          cudaMemcpyHostToDevice));

    double *h_sums = (double*) malloc(centroids_size);
    int *h_counts = (int*) malloc(K * sizeof(int));


    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);


    int threads = 256;                         // 8 warps per block
    int blocks = (n + threads - 1) / threads;  // enough blocks for all points


    for (int iter = 0; iter < MAX_ITER; iter++) {
        printf("Iteration %d/%d...\n", iter + 1, MAX_ITER);

        // Copy new centroids to GPU (24 doubles)
        CUDA_CHECK(cudaMemcpy(d_centroids, centroids, centroids_size,
                              cudaMemcpyHostToDevice));

        // Step 1: Assign points
        assign_clusters_kernel<<<blocks, threads>>>(
            d_points, d_centroids, d_assignments, n);
        CUDA_CHECK(cudaGetLastError());

        // Reset global accumulators
        CUDA_CHECK(cudaMemset(d_sums, 0, centroids_size));
        CUDA_CHECK(cudaMemset(d_counts, 0, K * sizeof(int)));

        // Step 2: Reduce sums & counts
        compute_sums_kernel<<<blocks, threads>>>(
            d_points, d_assignments, d_sums, d_counts, n);
        CUDA_CHECK(cudaGetLastError());

        // Copy results back to host
        CUDA_CHECK(cudaMemcpy(h_sums, d_sums, centroids_size,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_counts, d_counts, K * sizeof(int),
                              cudaMemcpyDeviceToHost));

        // Update centroids on CPU
        for (int k = 0; k < K; k++) {
            if (h_counts[k] == 0) continue;
            for (int f = 0; f < FEATURES; f++)
                centroids[k][f] = h_sums[k * FEATURES + f] / h_counts[k];
        }
    }


    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float cuda_ms;
    cudaEventElapsedTime(&cuda_ms, start, stop);

    printf("\nK-means CUDA time: %.4f seconds.\n\n",
           cuda_ms / 1000.0);


    printf("FINAL CENTROIDS:\n");
    for (int k = 0; k < K; k++) {
        printf("Cluster %d:\n", k);
        printf("  Distance:       %.2f\n", centroids[k][0]);
        printf("  Total Amount:   %.2f\n", centroids[k][1]);
        printf("  Passengers:     %.2f\n", centroids[k][2]);
        printf("  Hour:           %.2f\n\n", centroids[k][3]);
    }


   
    free(points);
    free(cluster);
    free(h_sums);
    free(h_counts);

    cudaFree(d_points);
    cudaFree(d_centroids);
    cudaFree(d_assignments);
    cudaFree(d_sums);
    cudaFree(d_counts);

    return 0;
}
