# Convert little-endian SPIR-V into host-order uint32_t literals.
file(READ "${INPUT}" binary HEX)
string(REGEX REPLACE "(..)(..)(..)(..)" "0x\\4\\3\\2\\1u,\n" words "${binary}")
file(WRITE "${OUTPUT}" "${words}")
