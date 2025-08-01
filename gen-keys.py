import os
import subprocess
import base64
import struct

output_root = "./keys"
num_keys = 50000
keys_per_dir = 1000
key_prefix = "key"

os.makedirs(output_root, exist_ok=True)

def parse_ssh_rsa_pubkey(pub_b64: str):
    raw = base64.b64decode(pub_b64)
    offset = 0

    def read_u32(data, i):
        return struct.unpack(">I", data[i:i+4])[0], i + 4

    def read_bytes(data, i, length):
        return data[i:i+length], i + length

    str_len, offset = read_u32(raw, offset)
    key_type, offset = read_bytes(raw, offset, str_len)
    if key_type != b"ssh-rsa":
        raise ValueError("Unsupported key type: %s" % key_type)

    e_len, offset = read_u32(raw, offset)
    e_bytes, offset = read_bytes(raw, offset, e_len)

    n_len, offset = read_u32(raw, offset)
    n_bytes, offset = read_bytes(raw, offset, n_len)

    return base64.b64encode(e_bytes + n_bytes).decode('utf-8')


for i in range(1, num_keys + 1):
    batch_dir = f"{i // keys_per_dir:04d}"
    batch_path = os.path.join(output_root, batch_dir)
    os.makedirs(batch_path, exist_ok=True)

    key_id = f"{key_prefix}-{i:08d}"
    priv_path = os.path.join(batch_path, key_id)
    pub_path = priv_path + ".pub"

    subprocess.run([
        "ssh-keygen", "-t", "rsa", "-b", "2048",
        "-f", priv_path,
        "-N", "",
        "-C", ""
    ], check=True)

    # Strip PEM wrapper from private key
    with open(priv_path, "r") as f:
        priv_lines = f.readlines()
    priv_b64 = ''.join(line for line in priv_lines if not line.startswith("-----"))
    with open(priv_path, "w") as f:
        f.write(priv_b64)

    # Strip key type and comment from public key
    with open(pub_path, "r") as f:
        parts = f.read().strip().split()
    if len(parts) < 2:
        raise ValueError(f"Invalid public key format in {pub_path}")
    pub_data = parse_ssh_rsa_pubkey(parts[1])
    with open(pub_path, "w") as f:
        f.write(pub_data + "\n")

