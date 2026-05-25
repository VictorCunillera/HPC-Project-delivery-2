/*
 * HPC Project - Convolution Operation
 * Delivery 2: Hybrid MPI + OpenMP static implementation
 *
 * Usage:
 *   mpirun -np <processes> ./hybridconv image.ppm kernel.txt output.ppm partitions
 *
 * Design summary:
 *   - MPI decomposes the image into static horizontal row blocks.
 *   - OpenMP parallelizes the per-pixel convolution inside each MPI rank.
 *   - Rank 0 reads the full PPM image and kernel, broadcasts them to all ranks,
 *     and gathers the valid output row blocks at the end.
 *   - The input replication avoids explicit halo exchange and makes boundary
 *     handling safe for any kernel radius. The cost of this design is extra
 *     memory consumption and broadcast traffic, which are discussed in the report.
 *   - MPI_Wtime() is used for global timing.
 *
 * Supported image format: P6 binary PPM and P3 ASCII PPM. Output is P6.
 */

#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#define MAX_KERNEL_VALUES 10000

typedef struct {
    int width;
    int height;
    int maxval;
    unsigned char *rgb;
} Image;

typedef struct {
    int size;
    float *values;
} Kernel;

static void abort_all(int rank, const char *msg) {
    if (rank == 0) fprintf(stderr, "Error: %s\n", msg);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
}

static void skip_ws_and_comments(FILE *f) {
    int c;
    while ((c = fgetc(f)) != EOF) {
        if (isspace(c)) continue;
        if (c == '#') {
            while ((c = fgetc(f)) != EOF && c != '\n') {}
            continue;
        }
        ungetc(c, f);
        return;
    }
}

static int read_token(FILE *f, char *buf, size_t n) {
    skip_ws_and_comments(f);
    size_t i = 0;
    int c;
    while ((c = fgetc(f)) != EOF && !isspace(c)) {
        if (c == '#') {
            while ((c = fgetc(f)) != EOF && c != '\n') {}
            break;
        }
        if (i + 1 < n) buf[i++] = (char)c;
    }
    buf[i] = '\0';
    return i > 0;
}

static Image read_ppm(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(EXIT_FAILURE); }

    char tok[256];
    if (!read_token(f, tok, sizeof(tok))) { fprintf(stderr, "Invalid PPM file\n"); exit(EXIT_FAILURE); }

    int binary = 0;
    if (strcmp(tok, "P6") == 0) binary = 1;
    else if (strcmp(tok, "P3") == 0) binary = 0;
    else { fprintf(stderr, "Unsupported PPM format: %s\n", tok); exit(EXIT_FAILURE); }

    if (!read_token(f, tok, sizeof(tok))) { fprintf(stderr, "Missing width\n"); exit(EXIT_FAILURE); }
    int w = atoi(tok);
    if (!read_token(f, tok, sizeof(tok))) { fprintf(stderr, "Missing height\n"); exit(EXIT_FAILURE); }
    int h = atoi(tok);
    if (!read_token(f, tok, sizeof(tok))) { fprintf(stderr, "Missing maxval\n"); exit(EXIT_FAILURE); }
    int maxv = atoi(tok);

    if (w <= 0 || h <= 0 || maxv <= 0 || maxv > 255) {
        fprintf(stderr, "Invalid PPM header\n");
        exit(EXIT_FAILURE);
    }

    size_t n = (size_t)w * (size_t)h * 3u;
    unsigned char *data = (unsigned char*)malloc(n);
    if (!data) { fprintf(stderr, "Not enough memory for image\n"); exit(EXIT_FAILURE); }

    if (binary) {
        if (fread(data, 1, n, f) != n) {
            fprintf(stderr, "Could not read P6 image data\n");
            exit(EXIT_FAILURE);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (!read_token(f, tok, sizeof(tok))) {
                fprintf(stderr, "Could not read P3 pixel data\n");
                exit(EXIT_FAILURE);
            }
            int v = atoi(tok);
            if (v < 0) v = 0;
            if (v > 255) v = 255;
            data[i] = (unsigned char)v;
        }
    }

    fclose(f);
    Image img = {w, h, maxv, data};
    return img;
}

static void write_ppm(const char *path, const Image *img) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(EXIT_FAILURE); }
    fprintf(f, "P6\n%d %d\n255\n", img->width, img->height);
    size_t n = (size_t)img->width * (size_t)img->height * 3u;
    if (fwrite(img->rgb, 1, n, f) != n) {
        fprintf(stderr, "Could not write output image\n");
        exit(EXIT_FAILURE);
    }
    fclose(f);
}

static Kernel read_kernel(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(EXIT_FAILURE); }

    size_t cap = 1024, count = 0;
    float *vals = (float*)malloc(cap * sizeof(float));
    if (!vals) { fprintf(stderr, "Out of memory\n"); exit(EXIT_FAILURE); }

    while (1) {
        float x;
        int r = fscanf(f, "%f", &x);
        if (r == 1) {
            if (count == cap) {
                cap *= 2;
                float *tmp = (float*)realloc(vals, cap * sizeof(float));
                if (!tmp) { fprintf(stderr, "Out of memory\n"); exit(EXIT_FAILURE); }
                vals = tmp;
            }
            vals[count++] = x;
        } else if (r == EOF) {
            break;
        } else {
            fgetc(f);
        }
    }
    fclose(f);

    int size = 0;
    float *k = NULL;

    /* Some kernel files store sizeX sizeY before the matrix values. */
    if (count >= 3) {
        int a = (int)vals[0];
        int b = (int)vals[1];
        if ((float)a == vals[0] && (float)b == vals[1] && a == b && a > 0 && (size_t)(a * b + 2) == count) {
            size = a;
            k = (float*)malloc((size_t)size * (size_t)size * sizeof(float));
            if (!k) { fprintf(stderr, "Out of memory\n"); exit(EXIT_FAILURE); }
            memcpy(k, vals + 2, (size_t)size * (size_t)size * sizeof(float));
        }
    }

    if (!k) {
        int s = (int)(sqrt((double)count) + 0.5);
        if (s <= 0 || (size_t)(s * s) != count || s * s > MAX_KERNEL_VALUES) {
            fprintf(stderr, "Kernel file does not contain a valid square matrix\n");
            exit(EXIT_FAILURE);
        }
        size = s;
        k = (float*)malloc((size_t)size * (size_t)size * sizeof(float));
        if (!k) { fprintf(stderr, "Out of memory\n"); exit(EXIT_FAILURE); }
        memcpy(k, vals, (size_t)size * (size_t)size * sizeof(float));
    }

    free(vals);
    Kernel ker = {size, k};
    return ker;
}

static unsigned char clamp_byte(float x) {
    int v = (int)lrintf(x);
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (unsigned char)v;
}

static void convolve_rows_omp(const unsigned char *in, unsigned char *out,
                              int width, int height,
                              const float *kernel, int ksize,
                              int row_start, int row_end) {
    int radius = ksize / 2;

    #pragma omp parallel for schedule(static)
    for (int y = row_start; y < row_end; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                float acc = 0.0f;
                for (int ky = 0; ky < ksize; ++ky) {
                    int yy = y + ky - radius;
                    if (yy < 0 || yy >= height) continue;
                    for (int kx = 0; kx < ksize; ++kx) {
                        int xx = x + kx - radius;
                        if (xx < 0 || xx >= width) continue;
                        acc += (float)in[((yy * width + xx) * 3) + c] * kernel[ky * ksize + kx];
                    }
                }
                out[(((y - row_start) * width + x) * 3) + c] = clamp_byte(acc);
            }
        }
    }
}

static void broadcast_input(int rank, Image *img, Kernel *ker) {
    int meta[4];
    if (rank == 0) {
        meta[0] = img->width;
        meta[1] = img->height;
        meta[2] = img->maxval;
        meta[3] = ker->size;
    }
    MPI_Bcast(meta, 4, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        img->width = meta[0];
        img->height = meta[1];
        img->maxval = meta[2];
        ker->size = meta[3];
        img->rgb = NULL;
        ker->values = NULL;
    }

    if (ker->size <= 0 || ker->size * ker->size > MAX_KERNEL_VALUES) {
        abort_all(rank, "Invalid kernel size");
    }

    size_t image_bytes = (size_t)img->width * (size_t)img->height * 3u;
    size_t kernel_count = (size_t)ker->size * (size_t)ker->size;

    if (rank != 0) {
        img->rgb = (unsigned char*)malloc(image_bytes);
        ker->values = (float*)malloc(kernel_count * sizeof(float));
        if (!img->rgb || !ker->values) abort_all(rank, "Out of memory after broadcast metadata");
    }

    MPI_Bcast(img->rgb, (int)image_bytes, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    MPI_Bcast(ker->values, (int)kernel_count, MPI_FLOAT, 0, MPI_COMM_WORLD);
}

static void static_mapping(int rank, int nproc, const Image *img, const Kernel *ker,
                           unsigned char **global_output, double *local_compute_time) {
    int base = img->height / nproc;
    int rem = img->height % nproc;
    int rows = base + (rank < rem ? 1 : 0);
    int start = rank * base + (rank < rem ? rank : rem);
    int end = start + rows;

    size_t local_bytes = (size_t)rows * (size_t)img->width * 3u;
    unsigned char *local_out = (unsigned char*)malloc(local_bytes > 0 ? local_bytes : 1);
    if (!local_out) abort_all(rank, "Out of memory for local output");

    double t0 = MPI_Wtime();
    convolve_rows_omp(img->rgb, local_out, img->width, img->height, ker->values, ker->size, start, end);
    double t1 = MPI_Wtime();
    *local_compute_time = t1 - t0;

    int *recvcounts = NULL;
    int *displs = NULL;
    if (rank == 0) {
        *global_output = (unsigned char*)malloc((size_t)img->width * (size_t)img->height * 3u);
        recvcounts = (int*)malloc((size_t)nproc * sizeof(int));
        displs = (int*)malloc((size_t)nproc * sizeof(int));
        if (!*global_output || !recvcounts || !displs) abort_all(rank, "Out of memory for gather");
        int offset = 0;
        for (int r = 0; r < nproc; ++r) {
            int rrows = base + (r < rem ? 1 : 0);
            recvcounts[r] = rrows * img->width * 3;
            displs[r] = offset;
            offset += recvcounts[r];
        }
    }

    MPI_Gatherv(local_out, (int)local_bytes, MPI_UNSIGNED_CHAR,
                rank == 0 ? *global_output : NULL, recvcounts, displs,
                MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    free(local_out);
    free(recvcounts);
    free(displs);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, nproc = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);

    if (argc != 5) {
        if (rank == 0) {
            fprintf(stderr, "Usage: %s image.ppm kernel.txt output.ppm partitions\n", argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    const char *image_path = argv[1];
    const char *kernel_path = argv[2];
    const char *out_path = argv[3];
    int partitions = atoi(argv[4]);
    if (partitions <= 0) partitions = 1;

    Image img = {0, 0, 255, NULL};
    Kernel ker = {0, NULL};

    double total_start = MPI_Wtime();
    double io_start = MPI_Wtime();
    if (rank == 0) {
        img = read_ppm(image_path);
        ker = read_kernel(kernel_path);
    }
    double read_time = MPI_Wtime() - io_start;

    broadcast_input(rank, &img, &ker);
    MPI_Barrier(MPI_COMM_WORLD);

    unsigned char *global_output = NULL;
    double local_compute_time = 0.0;
    double parallel_start = MPI_Wtime();
    static_mapping(rank, nproc, &img, &ker, &global_output, &local_compute_time);
    MPI_Barrier(MPI_COMM_WORLD);
    double parallel_time = MPI_Wtime() - parallel_start;

    double max_compute = 0.0, min_compute = 0.0, sum_compute = 0.0;
    MPI_Reduce(&local_compute_time, &max_compute, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_compute_time, &min_compute, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_compute_time, &sum_compute, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double write_start = MPI_Wtime();
        Image out = {img.width, img.height, 255, global_output};
        write_ppm(out_path, &out);
        double write_time = MPI_Wtime() - write_start;
        double total_time = MPI_Wtime() - total_start;
        double avg_compute = sum_compute / (double)nproc;
        double imbalance = (avg_compute > 0.0) ? max_compute / avg_compute : 0.0;

        printf("Image: %s\n", image_path);
        printf("Kernel: %s\n", kernel_path);
        printf("Output: %s\n", out_path);
        printf("Image size: %d x %d\n", img.width, img.height);
        printf("Kernel size: %d x %d\n", ker.size, ker.size);
        printf("Partitions argument: %d\n", partitions);
        printf("MPI processes: %d\n", nproc);
        printf("OpenMP threads/process: %d\n", omp_get_max_threads());
        printf("Total cores: %d\n", nproc * omp_get_max_threads());
        printf("Input read time: %.6f seconds\n", read_time);
        printf("Parallel region time: %.6f seconds\n", parallel_time);
        printf("Output write time: %.6f seconds\n", write_time);
        printf("Total elapsed time: %.6f seconds\n", total_time);
        printf("Compute time max/min/avg: %.6f / %.6f / %.6f seconds\n", max_compute, min_compute, avg_compute);
        printf("Imbalance ratio max/avg: %.3f\n", imbalance);
    }

    free(img.rgb);
    free(ker.values);
    if (rank == 0) free(global_output);

    MPI_Finalize();
    return EXIT_SUCCESS;
}
