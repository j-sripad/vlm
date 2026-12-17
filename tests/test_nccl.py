
import os
import torch
import torch.distributed as dist

def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    print('Local Rank', local_rank)
    torch.cuda.set_device(local_rank)

    dist.init_process_group(backend="nccl")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.device(f"cuda:{local_rank}")

        print(
            f"Rank {rank}/{world_size} | "
            f"GPU: {torch.cuda.get_device_name(local_rank)}"
        )

        # Each GPU starts with a different value.
        tensor = torch.tensor(
            [float(rank + 1)],
            device=device
        )

        print(f"Rank {rank}: Before = {tensor.item()}")

        # Aggregate values across all GPUs.
        dist.all_reduce(
            tensor,
            op=dist.ReduceOp.SUM
        )

        print(f"Rank {rank}: After = {tensor.item()}")

        expected = world_size * (world_size + 1) / 2

        assert tensor.item() == expected

        if rank == 0:
            print("NCCL communication test PASSED!")

    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
