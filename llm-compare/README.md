# Regular model vs tiny DeepSeek-V4.1-Flash

- `TYPE_ME.md`: all the code, in typing order
- `mine/`: type your files here
- `answers/`: the originals
- `check.py`: compares your file with the original

## Run the comparison

Work inside `mine/`, or inside `answers/` if you don't want to wait until everything is typed.

    pip install -r requirements.txt
    cd mine
    python data.py              # once
    python train.py regular 0   # one run: model name, then seed
    bash ../run_all.sh          # or all 9 runs on 4 GPUs, then the table
    python generate.py dsv41-0 "The sun is"

## What is compared

| Name | Model | Total | Active per token |
|---|---|---|---|
| `small` | Regular | 17.5M | 17.5M |
| `regular` | Regular | 32.0M | 32.0M |
| `dsv41` | Tiny DeepSeek | 31.5M | 17.3M |

All runs use the same text, batches, optimizer, and number of steps. A run that stops
picks up from its last save. To start again, delete its `.pt` and `.csv` files.

Both models use the same learning rate. A serious comparison would tune it for each model.
