# Origin and license

`engine/src/` started as a copy of [vjeux/pokemon-showdown-rs](https://github.com/vjeux/pokemon-showdown-rs)
at commit `605247d012383c896edf7c2a83c55f5aaa2bccef` (2026-01-25), a line-by-line Rust port of the
Pokemon Showdown battle simulator, published under the MIT license (see its `Cargo.toml`/README).
It has since been modified in this repository to match the pinned `@pkmn/sim` version exactly.

`engine/data/*.json` are generated from `@pkmn/sim` (Pokemon Showdown, MIT, (c) Guangcong Luo and
contributors) by `engine/tools/export_data.mjs`.

MIT License — Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions: The above copyright notice and
this permission notice shall be included in all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
