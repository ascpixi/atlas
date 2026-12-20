FROM rust:1-bookworm AS build
WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --locked

FROM debian:bookworm-slim AS models
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl

# We pin both models to an exact revision, so that the vectors of a post never change between builds.
ARG TEXT_MODEL=https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3
ARG IMAGE_MODEL=https://huggingface.co/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268

RUN mkdir -p /models/text /models/image \
    && curl -fsSL -o /models/text/config.json "$TEXT_MODEL/config.json" \
    && curl -fsSL -o /models/text/model.safetensors "$TEXT_MODEL/model.safetensors" \
    && curl -fsSL -o /models/text/tokenizer.json "$TEXT_MODEL/tokenizer.json" \
    && curl -fsSL -o /models/image/pytorch_model.bin "$IMAGE_MODEL/pytorch_model.bin"

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /build/target/release/atlas /usr/local/bin/atlas
COPY --from=models /models /models
COPY etc/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

VOLUME /data
EXPOSE 3000
ENTRYPOINT ["sh", "/usr/local/bin/docker-entrypoint.sh"]
