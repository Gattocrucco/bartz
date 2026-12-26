# bartz/config/jax_cache_key.py
#
# Copyright (c) 2026, The Bartz Contributors
#
# This file is part of bartz.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Print a key that changes when jax can't reuse its compilation cache.

The name of a cached program contains a hash of the program and of what else
affects its compilation: the version of jax, the xla flags, the cpu features.
Compile always the same program, to get a name that depends only on the rest.
"""

from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from jax import config, jit


def main() -> None:
    with TemporaryDirectory() as tmp, chdir(tmp):
        # WORKAROUND(jax<0.11.0): the path is relative, and thus always the same,
        # because older versions of jax include it in the hash
        config.update('jax_compilation_cache_dir', 'cache')
        config.update('jax_persistent_cache_min_entry_size_bytes', -1)
        config.update('jax_persistent_cache_min_compile_time_secs', 0)
        jit(lambda: 0)()
        (program,) = Path('cache').iterdir()
        _, key, _ = program.name.split('-')
        print(key)


if __name__ == '__main__':
    main()
