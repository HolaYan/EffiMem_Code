"""Let vLLM's OpenAI server take `"image_embeds": "file://<path>"` (v12, 2026-11-08).

vLLM 0.30 loads image_embeds only from base64 (MediaConnector.fetch_image_embedding). Our client and server share
the node, and an unpooled screenshot as embeds is ~31 MB (42 MB base64) - dozens per full-history prompt - so
vagent/trace/transport.embeds_part writes the tensor to VAGENT_EMBEDS_DIR and sends the path. This patches the
installed connector (idempotent, keeps a .orig copy): a `file://` string is read from disk and decoded with the
same loader as base64 (torch.load weights_only + vLLM's sparse/dense checks). Local paths only; our servers listen
on 127.0.0.1.

    .venv-vllm/bin/python scripts/patch_vllm_embeds_file.py            # patch (or report "already patched")
    .venv-vllm/bin/python scripts/patch_vllm_embeds_file.py --revert   # restore the .orig copy
"""
import shutil
import sys
from pathlib import Path

import vllm.multimodal.media.connector as c

MARK = "# vagent: file:// embeds"
OLD_SYNC = """        image_embedding_io = ImageEmbeddingMediaIO()

        return image_embedding_io.load_base64("", data)
"""
NEW_SYNC = f"""        image_embedding_io = ImageEmbeddingMediaIO()
        if data.startswith("file://"):   {MARK}
            with open(url2pathname(data[len("file://"):]), "rb") as f:
                return image_embedding_io.load_bytes(f.read())

        return image_embedding_io.load_base64("", data)
"""
OLD_ASYNC = """        image_embedding_io = ImageEmbeddingMediaIO()
        loop = asyncio.get_running_loop()

        return await loop.run_in_executor(
            global_thread_pool, image_embedding_io.load_base64, "", data
        )
"""
NEW_ASYNC = f"""        image_embedding_io = ImageEmbeddingMediaIO()
        loop = asyncio.get_running_loop()
        if data.startswith("file://"):   {MARK}
            return await loop.run_in_executor(global_thread_pool, self.fetch_image_embedding, data)

        return await loop.run_in_executor(
            global_thread_pool, image_embedding_io.load_base64, "", data
        )
"""


def main(argv):
    p = Path(c.__file__)
    orig = p.with_suffix(".py.orig")
    if "--revert" in argv:
        if orig.exists():
            shutil.copyfile(orig, p)
            print("reverted:", p)
        else:
            print("no .orig copy:", orig)
        return
    s = p.read_text()
    if MARK in s:
        print("already patched:", p)
        return
    if s.count(OLD_SYNC) != 1 or s.count(OLD_ASYNC) != 1:
        sys.exit(f"{p}: connector differs from vLLM 0.30; patch by hand")
    if not orig.exists():
        shutil.copyfile(p, orig)
    p.write_text(s.replace(OLD_SYNC, NEW_SYNC).replace(OLD_ASYNC, NEW_ASYNC))
    print("patched:", p, "(original kept as", orig.name + ")")


if __name__ == "__main__":
    main(sys.argv[1:])
