==================================================
                 NEXIR VIDEO EDITOR
==================================================

Nexir is a GPU-accelerated non-linear video editor written in Rust.

HOW TO RUN:
1. Double-click `nexir.exe` to launch the application.
   Keep the FFmpeg DLLs in the same folder as nexir.exe.

SYSTEM REQUIREMENTS:
- Windows 10/11 (64-bit)
- DirectX 12 compatible GPU
- A working GPU encoder is required for H.264 and H.265/HEVC export: NVIDIA
  NVENC or AMD AMF, with an up-to-date driver. Nexir ships an LGPL FFmpeg
  build and does not encode H.264/H.265 on the CPU, so with no hardware encoder
  available those exports stop with a message instead of falling back. Intel
  QSV is not available with the bundled FFmpeg build. Apple ProRes and VP9
  export works on the CPU.

DECODING:
Video decoding is done on the CPU by the bundled FFmpeg software decoders. The
LGPL FFmpeg build that ships here has no hardware video decoder, so playback
does not need and will not use NVDEC or D3D11VA/D3D12VA. Playback of
H.264/HEVC and other formats works on any DirectX 12 machine with no GPU
encoder present; 4K playback is CPU-bound, so decode headroom scales with the
number of CPU cores available.

LICENCE:
Nexir is proprietary software - see LICENSE.txt. The bundled FFmpeg libraries
and every other third-party component, including which FFmpeg build these DLLs
came from, are listed in THIRD_PARTY_NOTICES.md and FFMPEG_LICENSE.txt. The
font licence texts embedded in the binary are OFL-1.1.txt and UFL-1.0.txt.
