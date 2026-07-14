# Pre-relaxation device-transport spike

Do not define or enable a `DEVICE_HANDLE` execution boundary until this spike
has characterized the real Ray streaming path.

Run two Ray actors on topology-controlled placements and pass the same GPU
buffer producer-to-consumer without a host copy. Compare NVLink/CUDA IPC, UCX,
and NCCL where each is applicable. Exercise steady streaming and constrained
downstream consumption through the StreamingExecutor so its normal
backpressure is active.

Record, for every transport and placement:

- end-to-end latency, bandwidth, and observed D2H/H2D copy count;
- device allocation ownership and lifetime before, during, and after handoff;
- communicator setup, teardown, actor restart, and recreation behavior;
- required actor colocation and placement-group constraints;
- producer and consumer failure, cancellation, cleanup, and leaked allocations;
- queue depth and memory growth while downstream backpressure is applied.

Use those results to design the inter-actor transport and its enforcer. The V1
fusion backend deliberately contains neither component.
