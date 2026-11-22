import numpy as np
from PIL import Image

def _get_block_size(block_size):
    if isinstance(block_size, int):
        block_h = block_w = block_size
    elif isinstance(block_size, (tuple, list)) and len(block_size) == 2:
        block_h, block_w = block_size
    else:
        raise ValueError("block size must be an integer or a pair (height, width).")

    if (not isinstance(block_h, int) or isinstance(block_h, bool) or
            not isinstance(block_w, int) or isinstance(block_w, bool)):
        raise ValueError("Block height and width must be integers.")
    if block_h <= 0 or block_w <= 0:
        raise ValueError("Block height and width must be greater than zero.")
    return block_h, block_w

def _validate_image(image):
    image = np.asarray(image)
    if image.ndim not in (2, 3):
        raise ValueError("Image must be grayscale (H, W) or color (H, W, C).")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Image height and width must be greater than zero.")
    if image.ndim == 3 and image.shape[2] == 0:
        raise ValueError("Image must have at least one channel.")
    return image

class ImageIO:
    @staticmethod
    def load_image(path):
        with Image.open(path) as img:
            if img.mode == "L":
                return np.array(img)
            if img.mode == "RGBA":
                return np.array(img)
            return np.array(img.convert("RGB"))
    @staticmethod
    def save_image(path, image):
        image = _validate_image(image)
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)

        if image.ndim == 3 and image.shape[2] == 1:
            image = image[:, :, 0]
        Image.fromarray(image).save(path)


class Padder:
    @staticmethod
    def pad(image, block_size):
        image = _validate_image(image)
        block_h, block_w = _get_block_size(block_size)
        height, width = image.shape[:2]

        extra_h = (-height) % block_h
        extra_w = (-width) % block_w

        if image.ndim == 2:
            padding = ((0, extra_h), (0, extra_w))
        else:
            padding = ((0, extra_h), (0, extra_w), (0, 0))

        # Repeat edge pixels, avoiding an artificial black border.
        padded_image = np.pad(image, padding, mode="edge")
        return padded_image, {"original_shape": image.shape}
    @staticmethod
    def unpad(image, padding_info):
        image = np.asarray(image)
        if isinstance(padding_info, dict):
            original_shape = padding_info["original_shape"]
        else:
            original_shape = padding_info
        height, width = original_shape[:2]
        return image[:height, :width, ...].copy()


class BlockProcessor:
    @staticmethod
    def split_into_blocks(image, block_size):
        image = _validate_image(image)
        block_h, block_w = _get_block_size(block_size)
        height, width = image.shape[:2]

        if height % block_h != 0 or width % block_w != 0:
            raise ValueError("Pad the image before splitting it into blocks.")

        rows = height // block_h
        cols = width // block_w

        if image.ndim == 2:
            shaped = image.reshape(rows, block_h, cols, block_w)
            shaped = shaped.transpose(0, 2, 1, 3)
            channels = 1
        else:
            channels = image.shape[2]
            shaped = image.reshape(rows, block_h, cols, block_w, channels)
            shaped = shaped.transpose(0, 2, 1, 3, 4)

        blocks = shaped.reshape(rows * cols, -1)
        layout = {
            "image_shape": image.shape,
            "block_height": block_h,
            "block_width": block_w,
            "rows": rows,
            "cols": cols,
            "channels": channels,
        }
        return blocks, layout
    @staticmethod
    def merge_blocks(blocks, layout):
        blocks = np.asarray(blocks)
        image_shape = tuple(layout["image_shape"])
        block_h = layout["block_height"]
        block_w = layout["block_width"]
        rows = layout["rows"]
        cols = layout["cols"]
        expected_count = rows * cols
        expected_vector_size = block_h * block_w * layout["channels"]

        if blocks.ndim != 2:
            raise ValueError("blocks must be a 2-D array with one vector per row.")
        if blocks.shape[0] != expected_count:
            raise ValueError("The number of blocks does not match the image layout.")
        if blocks.shape[1] != expected_vector_size:
            raise ValueError("The vector size does not match the block layout.")

        if len(image_shape) == 2:
            shaped = blocks.reshape(rows, cols, block_h, block_w)
            return shaped.transpose(0, 2, 1, 3).reshape(image_shape)

        channels = image_shape[2]
        shaped = blocks.reshape(rows, cols, block_h, block_w, channels)
        return shaped.transpose(0, 2, 1, 3, 4).reshape(image_shape)