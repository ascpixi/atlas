<p align="center">
    <img src="etc/banner.png" width="100%" height="auto"> <br>
</p>

**Atlas** is an experimental, machine-learning-aided Bluesky feed generator, which learns from the preferences of its users via publicly available data.

For details on how our recommendation algorithm is built, check out the [whitepaper](./WHITEPAPER.md)!

> [!WARNING]
> Atlas is still a work in progress.

## Training your own model
You'll need [Rust](https://rustup.rs) and Python 3, with `duckdb`, `numpy`, and [PyTorch](https://pytorch.org/get-started/locally/).

First, capture some likes from Bluesky. The last 8 hours are only used for testing, so you'll want at least a day of data, which takes up about 1.5 GB.
```sh
cd atlas
cargo run --release -- ingest

# you can also capture data in the past to get it done quicker!
cargo run --release -- ingest --from 2026-12-18T00:00:00Z
```

Then, train the model on what you've captured:
```sh
cd training
python prepare.py ../atlas/data/events --out data
python train.py data/likes.parquet --out out
```

You can then evaluate the model:
```sh
python evaluate_posts.py data out
```
