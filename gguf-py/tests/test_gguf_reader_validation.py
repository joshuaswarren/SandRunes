import struct
import numpy as np
import pytest

from gguf import GGUFEndian, GGUFReader, GGUFValueType, GGUFWriter


def _write_gguf(path, n_dims_field, dims, offset=0):
    buf = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)  # version 3, 1 tensor, 0 kv
    name = b'bad_tensor'
    buf += struct.pack('<Q', len(name)) + name
    buf += struct.pack('<I', n_dims_field)
    for d in dims:
        buf += struct.pack('<Q', d)
    buf += struct.pack('<I', 0)  # dtype F32
    buf += struct.pack('<Q', offset)  # tensor offset
    buf += b'\x00' * 64
    path.write_bytes(buf)


@pytest.mark.parametrize("endian", [GGUFEndian.LITTLE, GGUFEndian.BIG])
def test_string_array_parts_are_writable_views(tmp_path, endian):
    path = tmp_path / "tokenizer.gguf"
    writer = GGUFWriter(path, "qwen4exp", endianess=endian)
    writer.add_token_list(["cat", "", "猫", " tokenizer"])
    writer.add_eos_token_id(3)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()

    reader = GGUFReader(path, mode="r+")
    field = reader.fields["tokenizer.ggml.tokens"]
    assert reader.endianess == endian
    assert field.types == [GGUFValueType.ARRAY, GGUFValueType.STRING]
    assert field.data == [6, 8, 10, 12]
    assert [field.parts[idx - 1].item() for idx in field.data] == [3, 0, 3, 10]
    assert field.contents() == ["cat", "", "猫", " tokenizer"]
    assert field.contents(-2) == "猫"
    assert field.contents(slice(1, 3)) == ["", "猫"]
    assert reader.fields["tokenizer.ggml.eos_token_id"].contents() == 3

    field.parts[field.data[0]][:] = np.frombuffer(b"dog", dtype=np.uint8)
    reader.data.flush()
    assert GGUFReader(path).fields["tokenizer.ggml.tokens"].contents(0) == "dog"


def test_n_dims_upper_bound(tmp_path):
    # crafted file claims 1_000_000 dims; must be rejected, not read past EOF
    p = tmp_path / 'evil_ndims.gguf'
    _write_gguf(p, 1_000_000, [1] * 8)
    with pytest.raises(ValueError, match='exceeds GGML_MAX_DIMS'):
        GGUFReader(p)


def test_dims_product_no_uint64_wraparound(tmp_path):
    # dims whose true product overflows uint64; np.prod would wrap to 4 and
    # silently pass an undersized read. The reader must not accept it.
    dims = [4194305, 4194305, 211106198978564]
    assert int(np.prod(np.array(dims, dtype=np.uint64))) == 4  # the wrap bug
    p = tmp_path / 'evil_overflow.gguf'
    _write_gguf(p, len(dims), dims)
    with pytest.raises(ValueError):
        GGUFReader(p)


def test_tensor_offset_no_uint64_wraparound(tmp_path):
    # offset 2**64 - 1 must be rejected, not wrap around
    p = tmp_path / 'evil_offset.gguf'
    _write_gguf(p, 1, [4], offset=2**64 - 1)
    with pytest.raises(ValueError, match='exceeds file size'):
        GGUFReader(p)
