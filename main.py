import argparse
from file_handler import BitStreamIO, MetricsCalculator, Codebook
from image_processor import ImageIO


def parse_args():
    parser = argparse.ArgumentParser("Vector Quantization Algorithm")
    parser.add_argument("-i", "--image", type = str, required = True, help = "plz, input image")
    parser.add_argument("-b", "--block_size", type = int, default = 4, help = "input size of block")
    parser.add_argument("-c", "--codebook_size", type = int, default = 256, help = "input size of codebook")
    parser.add_argument("-m", "--mode", type = str, choices = ["compress", "decompress"], default = "compress", help = "Compress or Decompress")
    parser.add_argument("-f", "--file", default = "compressed_file.bin", help = "Name of the compressed binary file")
    args = parser.parse_args()
    return args

def run():
    args = parse_args()
    if args.mode == "Compress":
        image = args.image
        vectors = ImageIO.load_image(image)

        #compress code

    else:
        compressed_file = args.file
        BitStreamIO.read(args.file)

        #decompress code

    # ratio = MetricsCalculator.calculate_compression_ratio()
    # print(f"Ratio = {ratio}")