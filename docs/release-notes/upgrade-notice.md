**Coming from v0.1.2 or earlier?** Download the ZIP from this release
and install it into a fresh or emptied folder. Earlier builds shipped
a GPL FFmpeg build and their in-app updater replaces only `nexir.exe`,
so an in-place update would leave the old DLLs behind. The asset is
now named `nexir-windows-x86_64.zip` instead of
`nexir-x86_64-pc-windows-msvc.zip`; pre-0.1.3 builds therefore report
"up to date" and will not offer this release automatically.

H.264 and HEVC export need a GPU encoder (NVIDIA NVENC or AMD AMF).
There is no software fallback; see `THIRD_PARTY_NOTICES.md`.
