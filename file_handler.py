import struct
import numpy as np
import os

class BitStreamIO:
    @staticmethod
    def write(file_name = "compressed_file.bin", height = 0, width = 0, block_size = 0, codebook_size = 0, indices = np.array([])):
        with open(file_name, "wb") as file:
            header_bytes = struct.pack("HHBH", height, width, block_size, codebook_size)
            file.write(header_bytes)
            file.write(indices.tobytes())

    @staticmethod
    def read(file_name):
        with open(file_name, "rb") as file:
            header_bytes = file.read(7)
            height, width, block_size, codebook_size = struct.unpack("HHBH", header_bytes)
            payload = file.read()

            if codebook_size <= 256:
                index_size = np.uint8 # 1 byte
            else:
                index_size = np.uint16 # 2 bytes

            indices = np.frombuffer(payload, index_size)

            return height, width, block_size, codebook_size, indices

class codebook:
    @staticmethod
    def save(file_name = "codebook.npy", codebook_data = None):
        np.save(file_name, codebook_data)
        print(f"Codebook saved to {file_name}")

    @staticmethod
    def load(file_name = "codebook.npy"):
        codebook_data = np.load(file_name)
        return codebook_data

    @staticmethod
    def get(codebook_data, index):
        return codebook_data[index]

class MetricsCalculator:
    @staticmethod
    def calculate_compression_ratio\
                    (width,
                     height,
                     channels = 1,
                     codebook = np.array([]),
                     compressed_file_name = "compressed_file.bin"
                     ):
        if not os.path.exists(compressed_file_name):
            return 0.0
        codebook_size = 0
        if codebook is not None:
            codebook_size = codebook.nbytes
        original_image = width * height * channels
        compressed_file_size = os.path.getsize(compressed_file_name)
        total_compressed_size = compressed_file_size + codebook_size
        if total_compressed_size == 0: return 0.0
        
        ratio = original_image / total_compressed_size
        return ratio