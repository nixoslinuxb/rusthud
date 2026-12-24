fn main() {
    // Keep internal references bound to this library's own functions; libvulkan
    // exports the same symbol names (vkGetInstanceProcAddr, ...) globally and
    // ELF interposition would otherwise redirect them into the loader.
    println!("cargo:rustc-link-arg=-Wl,-Bsymbolic");
}
