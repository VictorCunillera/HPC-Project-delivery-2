# HPC Project - Delivery 2: Hybrid MPI-OpenMP Convolution

This folder contains the source code for Delivery 2 of the HPC convolution project.
The selected strategy is **static mapping of tasks**.

## Design

- MPI decomposes the image by horizontal row blocks.
- OpenMP parallelizes the convolution loop inside each MPI rank.
- Rank 0 reads the image and kernel, broadcasts them to all ranks, gathers the output row blocks, and writes the final PPM image.
- `MPI_Wtime()` is used for timing.
- The same program interface as the serial/OpenMP versions is preserved:

```bash
./hybridconv image.ppm kernel.txt output.ppm partitions
```

## Build

```bash
make
```

## Example execution

```bash
export OMP_NUM_THREADS=4
mpirun -np 4 ./hybridconv \
  /share/apps/files/convolution/images/im03.ppm \
  /share/apps/files/convolution/kernel/Kernel49x49_Random2.txt \
  output_im03_k49_hybrid.ppm \
  1
```

## Queue execution

Use the provided script as a template:

```bash
qsub scripts/run-hybrid-static.sh
```

