#!/bin/bash

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

make

mpirun -np ${NSLOTS:-4} ./hybridconv \
  /share/apps/files/convolution/images/im03.ppm \
  /share/apps/files/convolution/kernel/Kernel49x49_Random2.txt \
  output_im03_k49_hybrid.ppm \
  1
