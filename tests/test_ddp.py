
import os
import torch
import torch.nn as nn
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


def main():
    # initialize the distributed setup:

    # get rank
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank) # each gpu gets a process, so the local rank is basic enumeration of the GPU id on devide

    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    device = torch.device(f"cuda:{local_rank}")


    try:
        torch.manual_seed(42)
        x = torch.randn(4096, 1)
        y = 3 * x + 2

        dataset = TensorDataset(x, y)

        # you need a distributed sampler there

        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank, # global rank,
            shuffle=True
        )

        loader = DataLoader(
            dataset,
            batch_size=64,
            sampler=sampler
        )


        # model
        
        model = nn.Linear(1, 1).to(device)

        model = DDP(
            model,
            device_ids=[local_rank]
        )
        criterion = nn.MSELoss()

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.05
        )
        for epoch in range(5):

            sampler.set_epoch(epoch)

            loss_sum = torch.zeros((), device=device)
            sample_count = 0

            for inputs, targets in loader:

                inputs = inputs.to(device)
                targets = targets.to(device)

                optimizer.zero_grad(set_to_none=True)

                predictions = model(inputs)

                loss = criterion(predictions, targets)

                loss.backward()

                optimizer.step()

                loss_sum += loss.detach() * inputs.size(0)
                sample_count += inputs.size(0)

            # Aggregate metrics across workers.
            metrics = torch.stack([
                loss_sum,
                torch.tensor(
                    float(sample_count),
                    device=device
                )
            ])

            dist.all_reduce(
                metrics,
                op=dist.ReduceOp.SUM
            )

            global_loss = metrics[0] / metrics[1]

            if rank == 0:
                print(
                    f"Epoch {epoch + 1} | "
                    f"Loss: {global_loss.item():.6f}"
                )

        # ---------------------------
        # 6. Inspect trained parameters
        # ---------------------------
        if rank == 0:
            print("Weight:", model.module.weight.item())
            print("Bias:", model.module.bias.item())

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()


