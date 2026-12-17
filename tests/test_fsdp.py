
import os
import torch
import torch.nn as nn
import torch.distributed as dist

from torch.distributed.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import (
    DataLoader,
    TensorDataset,
    DistributedSampler
)


def main():

    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)

    dist.init_process_group("nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")

    try:

        # 1. Dataset
        torch.manual_seed(42)

        x = torch.randn(4096, 128)
        y = 2 * x + 0.5

        dataset = TensorDataset(x, y)

        sampler = DistributedSampler(dataset)

        loader = DataLoader(
            dataset,
            batch_size=64,
            sampler=sampler
        )

        # 2. Device mesh
        mesh = init_device_mesh(
            "cuda",
            (world_size,)
        )

        # 3. Model
        model = nn.Sequential(
            nn.Linear(128, 512),
            nn.GELU(),
            nn.Linear(512, 128)
        ).to(device)

        # 4. Shard each linear layer
        fully_shard(model[0], mesh=mesh)
        fully_shard(model[2], mesh=mesh)

        # Shard root model
        fully_shard(model, mesh=mesh)

        # 5. Inspect sharded parameters
        weight = model[0].weight

        print(
            f"Rank {rank} | "
            f"Global shape: {weight.shape} | "
            f"Local shape: {weight.to_local().shape}"
        )

        # 6. Initialize optimizer AFTER sharding
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.003
        )

        criterion = nn.MSELoss()

        # 7. Training
        for epoch in range(10):

            sampler.set_epoch(epoch)
            loss_sum = torch.zeros((), device=device)

            for inputs, targets in loader:

                inputs = inputs.to(device)
                targets = targets.to(device)

                optimizer.zero_grad(set_to_none=True)

                output = model(inputs)

                loss = criterion(output, targets)

                loss.backward()

                optimizer.step()

                loss_sum += loss.detach()

            dist.all_reduce(
                loss_sum,
                op=dist.ReduceOp.SUM
            )

            global_loss = loss_sum / (
                len(loader) * world_size
            )

            if rank == 0:
                print(
                    f"Epoch {epoch + 1} | "
                    f"Loss: {global_loss.item():.6f}"
                )

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
