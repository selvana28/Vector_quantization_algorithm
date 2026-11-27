import argparse
import os

import numpy as np

from file_handler import BitStreamIO, MetricsCalculator, Codebook
from image_processor import ImageIO, Padder, BlockProcessor
from vq import LBGTrainer, Encoder, Decoder, DistanceMetric


def parse_args():
    parser = argparse.ArgumentParser("Vector Quantization Algorithm")
    parser.add_argument("-i", "--image", type = str, required = True, help = "plz, input image")
    parser.add_argument("-b", "--block_size", type = int, default = 4, help = "input size of block")
    parser.add_argument("-c", "--codebook_size", type = int, default = 256, help = "input size of codebook")
    parser.add_argument("-m", "--mode", type = str, choices = ["compress", "decompress"], default = "compress", help = "Compress or Decompress")
    parser.add_argument("-f", "--file", default = "compressed_file.bin", help = "Name of the compressed binary file")
    args = parser.parse_args()
    return args

class VQCompressor:
    @staticmethod
    def compress(args):
        print("Loading image...")
        image_array = ImageIO.load_image(args.image)
        height, width = image_array.shape[:2]
        channels = 1 if image_array.ndim == 2 else image_array.shape[2]

        print(f"Padding and splitting into {args.block_size}x{args.block_size} blocks...")
        padded_image, _ = Padder.pad(image_array, args.block_size)
        blocks, _ = BlockProcessor.split_into_blocks(padded_image, args.block_size)

        print(f"Training LBG codebook (Size: {args.codebook_size})...")
        metric = DistanceMetric(mode = "manhattan")
        trainer = LBGTrainer(target_size = args.codebook_size, metric = metric)
        codebook = trainer.train(blocks)

        print("Encoding blocks...")
        encoder = Encoder(codebook = codebook, metric=metric)

        indices = encoder.encode(blocks)
        indices = indices.astype(np.uint8) if args.codebook_size <= 256 else indices.astype(np.uint16)

        print("Saving compressed files...")
        BitStreamIO.write(
            file_name = args.file,
            height = height,
            width = width,
            block_size = args.block_size,
            codebook_size = args.codebook_size,
            indices = indices
        )
        Codebook.save(file_name = "codebook.npy", codebook = codebook)

        ratio = MetricsCalculator.calculate_compression_ratio(
            width = width,
            height = height,
            channels = channels,
            codebook = codebook,
            compressed_file_name = args.file
        )
        print(f"Compression Done! Ratio: {ratio}")

class VQDecompressor:
    @staticmethod
    def decompress(args):
        print("Reading compressed files...")
        height, width, block_size, codebook_size, indices = BitStreamIO.read(args.file)
        codebook = Codebook.load("codebook.npy")

        print("Decoding indices...")
        decoder = Decoder(codebook = codebook)
        reconstructed_blocks = decoder.decode(indices)

        padded_h = height + (-height % block_size)
        padded_w = width + (-width % block_size)

        channels = 1 if (block_size * block_size) == codebook.shape[1] else 3
        image_shape = (padded_h, padded_w) if channels == 1 else (padded_h, padded_w, channels)

        layout = {
            "image_shape": image_shape,
            "block_height": block_size,
            "block_width": block_size,
            "rows": padded_h // block_size,
            "cols": padded_w // block_size,
            "channels": channels
        }

        print("Merging blocks and removing padding...")
        merged_image = BlockProcessor.merge_blocks(reconstructed_blocks, layout)
        final_shape = (height, width) if channels == 1 else (height, width, channels)
        final_image = Padder.unpad(merged_image, {"original_shape": final_shape})

        output_name = f"reconstructed_{os.path.basename(args.image).split('.')[0]}.png"
        ImageIO.save_image(output_name, final_image)
        print(f"Decompression Done! Saved as '{output_name}'")

def run():
    args = parse_args()

    if args.mode == "compress":
        VQCompressor.compress(args)
    else:
        VQDecompressor.decompress(args)

if __name__ == "__main__":
    run()