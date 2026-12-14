#pragma once
using Word = unsigned int;
static_assert(sizeof(Word) == 4, "Histogram inputs and counts use 32-bit words");

extern "C" int hist_begin(const Word *, int count, int bins, int frames);
extern "C" int hist_step();
extern "C" int hist_read(Word *);
extern "C" int hist_end();
extern "C" int hist_sync();
extern "C" int hist_live();
