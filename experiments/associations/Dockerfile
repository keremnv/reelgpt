ARG CUDA_BASE=reelgpt:phase0b-cuda
FROM ${CUDA_BASE}
RUN printf '%s\n' \
    'torchvision @ https://download-r2.pytorch.org/whl/cu126/torchvision-0.22.1%2Bcu126-cp311-cp311-manylinux_2_28_x86_64.whl#sha256=b49a0e0c10680e8ee8cb703227640a4b6376d5a285fe73b3254f304707cd8d2f' \
    'pillow==13.0.0 --hash=sha256:a625df9a2a5597fa5e5266e01aefc82604bb85d291e3547981e863560d75da6c' \
    > /tmp/vision-requirements.txt && uv pip install --no-deps --require-hashes -r /tmp/vision-requirements.txt
