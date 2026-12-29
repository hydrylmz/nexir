// src/tests/gpu_wait.rs
//
// The export's bounded GPU waits (`src/export/gpu_wait.rs`), against a real device.
//
// WHAT THESE TESTS DEFEND. The export waits on the GPU in two places: it reads a
// rendered frame back to the CPU for the software-encoder path, and it hands a
// finished texture to NVENC for the zero-copy path. Both used `poll(Maintain::
// WaitForSubmissionIndex)`, and `wgpu-core` 0.19 throws away the timeout of its own
// fence wait (`device/resource.rs:331-338`), so after 5 s a submission counted as
// complete whether the GPU had run it or not and the export shipped a frame that was
// still being written. Both now wait on `wgpu`'s own completion callback, driven by a
// non-blocking poll, with a limit of this project's own.
//
// The unit tests beside that code prove the limit is honoured, using a driver that
// reports nothing — the only way to test a bound without a wedged GPU, which this
// repository has never had. What they cannot reach is the other half of the claim:
// that a real `Maintain::Poll` really delivers the real callbacks, so healthy frames
// keep working instead of merely being cut off later, and that a delivered callback
// means the bytes are actually there. That needs a device, and is what this file is for.
// If a future `wgpu` only delivered map callbacks from a blocking poll, or fired the
// submitted-work closure early, these tests are where it shows.

#[cfg(test)]
mod gpu_wait {
    use crate::export::gpu_wait::{self, GPU_WAIT};
    use crate::export::readback::FrameReadback;
    use crate::render::device::GpuDevice;

    const W: u32 = 4;
    const H: u32 = 4;
    /// Bytes per pixel: the readback staging format is `Rgba16Float`, whatever the
    /// swapchain format of the device under test happens to be.
    const BPP: usize = 8;
    /// Bytes of real pixel data in one readback row.
    const ROW: usize = W as usize * BPP;
    /// The row stride `wgpu` requires for texture↔buffer copies and the one
    /// `FrameReadback` pads to. 32 bytes of data in a 256-byte row keeps the padded
    /// path interesting: a canvas whose row already divided evenly would take the
    /// `raw_bpr == pad_bpr` shortcut in `map_strip_unmap` and exercise nothing about
    /// the layout.
    const PADDED_ROW: usize = 256;

    /// A frame in which no two bytes are the same.
    ///
    /// Flat data would let a readback that returned early pass: the buffer is zeroed
    /// and so is a black frame. These values are arbitrary bits — nothing here reaches
    /// a shader — and what matters is that a stride slip, a row mix-up, a wrong offset
    /// or a copy that never ran all change them.
    fn pattern() -> Vec<u8> {
        (0..ROW * H as usize)
            .map(|i| ((i as u64 * 37 + 11) % 251) as u8)
            .collect()
    }

    /// `pattern()` laid out the way the GPU stores it: `ROW` bytes of data per row,
    /// padded to `PADDED_ROW`.
    fn padded_pattern() -> Vec<u8> {
        let want = pattern();
        let mut padded = vec![0u8; PADDED_ROW * H as usize];
        for r in 0..H as usize {
            padded[r * PADDED_ROW..r * PADDED_ROW + ROW]
                .copy_from_slice(&want[r * ROW..(r + 1) * ROW]);
        }
        padded
    }

    /// Put `pattern()` on the GPU: staging buffer → texture → `slot` of a real
    /// `FrameReadback`, all in one submission.
    ///
    /// One submission on purpose. Staging the pixels with `write_buffer` and syncing
    /// before submitting the readback copy would add a GPU round trip the production
    /// path does not have, and a wait that returned too early could hide behind it.
    ///
    /// Returns the readback and the bytes the GPU was told to write.
    fn fill_slot(device: &GpuDevice, slot: usize) -> (FrameReadback, Vec<u8>) {
        let padded = padded_pattern();

        let staging = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_wait_staging"),
            size: padded.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let texture = device.create_texture(
            Some("gpu_wait_src"),
            W,
            H,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        );

        device.queue.write_buffer(&staging, 0, &padded);

        let readback = FrameReadback::new(device, W, H).expect("4x4 readback buffers");
        let mut encoder = device.begin_frame();
        encoder.copy_buffer_to_texture(
            wgpu::ImageCopyBuffer {
                buffer: &staging,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(PADDED_ROW as u32),
                    rows_per_image: Some(H),
                },
            },
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
        );
        readback.record_copy(&mut encoder, &texture, slot);
        device.submit(encoder);

        (readback, pattern())
    }

    /// The whole production path of the software-encoder branch: bounded wait, map,
    /// strip the padding out of the mapped view, unmap, owned bytes out.
    #[test]
    fn map_strip_unmap_returns_the_bytes_the_gpu_wrote() {
        let device = pollster::block_on(GpuDevice::new_headless()).unwrap();
        let (mut readback, want) = fill_slot(&device, 0);

        let got = readback
            .map_strip_unmap(0, &device)
            .expect("the wait returns once the copy that wrote the slot is done");

        assert_eq!(
            got, want,
            "the readback must be the frame the GPU wrote, row for row"
        );
    }

    /// `map_read` is the other entry point, and the one with no caller today: it would
    /// have rotted silently, the way `export_integration.rs` did, if nothing had ever
    /// run it.
    #[test]
    fn map_read_sees_the_same_frame_through_the_padded_rows() {
        let device = pollster::block_on(GpuDevice::new_headless()).unwrap();
        let (readback, want) = fill_slot(&device, 1);

        {
            let view = readback
                .map_read(1, &device)
                .expect("the wait returns once the copy that wrote the slot is done");
            for r in 0..H as usize {
                assert_eq!(
                    &view[r * PADDED_ROW..r * PADDED_ROW + ROW],
                    &want[r * ROW..(r + 1) * ROW],
                    "row {r} of the mapped view"
                );
            }
        }
        readback.unmap(1);
    }

    /// The ping-pong contract: every frame re-maps a slot the frame before it unmapped,
    /// so a wait that left a buffer in a state a second `map_async` could not re-enter
    /// would stall the export on frame 3, not on frame 1.
    #[test]
    fn a_slot_can_be_mapped_again_after_it_is_unmapped() {
        let device = pollster::block_on(GpuDevice::new_headless()).unwrap();
        let (readback, want) = fill_slot(&device, 0);

        for pass in 0..3 {
            let view = readback
                .map_read(0, &device)
                .unwrap_or_else(|e| panic!("pass {pass}: the slot should map again, got {e}"));
            assert_eq!(
                &view[..ROW],
                &want[..ROW],
                "pass {pass}: the slot should still hold the frame"
            );
            drop(view);
            readback.unmap(0);
        }
    }

    /// The signal the NVENC hand-off now waits on, against a device.
    ///
    /// `record_submitted_work` + `wait_for_submitted_work` replace
    /// `poll(WaitForSubmissionIndex))` at both hand-off points in `renderer.rs`, so the
    /// two things that matter about them are testable without NVENC: that a non-blocking
    /// poll delivers the closure at all, and that when it does, the copy the submission
    /// carried has really landed. The second is checked by reading the frame the same
    /// submission wrote — an early closure would find the destination still zeroed.
    #[test]
    fn a_submitted_work_token_means_the_copy_it_covered_has_landed() {
        let device = pollster::block_on(GpuDevice::new_headless()).unwrap();
        let (mut readback, want) = fill_slot(&device, 0);

        let token = gpu_wait::record_submitted_work(&device);
        gpu_wait::wait_for_submitted_work(&token, &device, GPU_WAIT)
            .expect("a real submission completes, and a real poll delivers the callback");

        // Nothing here waits on the GPU a second time to be safe: if the token had
        // arrived before the copy, these are the bytes a torn frame would have shipped,
        // and the map below is the only way to see them.
        let bytes = readback
            .map_strip_unmap(0, &device)
            .expect("the slot maps after its submission completed");
        assert_eq!(
            bytes, want,
            "the token was delivered before the copy it covered had landed"
        );
    }

    /// Tokens are per submission and each one gets delivered.
    ///
    /// This is the production shape of the NVENC loop in miniature — submit a frame,
    /// register its completion, wait for it, take the next — repeated over the same
    /// slot the way the export reuses its staging slots. A closure `wgpu` lost or
    /// attached to the wrong submission would leave one round waiting on a callback that
    /// never comes, which is the 30 s bound firing rather than a silent wrong answer.
    #[test]
    fn every_submission_in_a_reused_slot_gets_its_own_completion() {
        let device = pollster::block_on(GpuDevice::new_headless()).unwrap();
        let padded = padded_pattern();

        let staging = device.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_wait_round_staging"),
            size: padded.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let texture = device.create_texture(
            Some("gpu_wait_round_src"),
            W,
            H,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        );
        let mut readback = FrameReadback::new(&device, W, H).expect("4x4 readback buffers");

        for round in 0..3u8 {
            // A frame that differs every round, so a token that let the export read the
            // *previous* round's frame is caught rather than admired.
            let want: Vec<u8> = pattern().into_iter().map(|b| b ^ (round * 31)).collect();
            let mut round_padded = vec![0u8; PADDED_ROW * H as usize];
            for r in 0..H as usize {
                round_padded[r * PADDED_ROW..r * PADDED_ROW + ROW]
                    .copy_from_slice(&want[r * ROW..(r + 1) * ROW]);
            }
            device.queue.write_buffer(&staging, 0, &round_padded);

            let mut encoder = device.begin_frame();
            encoder.copy_buffer_to_texture(
                wgpu::ImageCopyBuffer {
                    buffer: &staging,
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(PADDED_ROW as u32),
                        rows_per_image: Some(H),
                    },
                },
                wgpu::ImageCopyTexture {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: W,
                    height: H,
                    depth_or_array_layers: 1,
                },
            );
            readback.record_copy(&mut encoder, &texture, 0);
            device.submit(encoder);

            let token = gpu_wait::record_submitted_work(&device);
            gpu_wait::wait_for_submitted_work(&token, &device, GPU_WAIT).unwrap_or_else(|e| {
                panic!("round {round}: its own submission should complete, got {e}")
            });

            let bytes = readback
                .map_strip_unmap(0, &device)
                .unwrap_or_else(|e| panic!("round {round}: the slot should map, got {e}"));
            assert_eq!(bytes, want, "round {round} read back the wrong frame");
        }
    }

    /// What is *not* claimed here, recorded so nobody reads more into the tests above
    /// than they carry.
    ///
    /// No test in this file can prove the callback never fires early. Observing that
    /// would mean looking at the token in the window between an early delivery and the
    /// real end of the work, and every instrument that reads the result of that work has
    /// to wait for the work. The historical defect was worse than early and needs a GPU
    /// operation longer than `wgpu`'s 5 s fence timeout — a real wedge, which this
    /// repository has never reproduced. What rests on the source instead, with the line
    /// numbers in `src/export/gpu_wait.rs`: the closure is attached to the newest live
    /// submission (`wgpu-core-0.19.4/src/device/life.rs:407-411`) and fired only when
    /// that submission retires, decided from the fence value
    /// (`life.rs:346-373`), which under `Maintain::Poll` comes from `get_fence_value`, a
    /// read and not a wait.
    #[test]
    fn what_these_tests_cannot_show_is_on_the_record() {
        // The assertion is that this file says so out loud; see the doc comment.
        assert!(
            GPU_WAIT > std::time::Duration::from_secs(5),
            "the bound has to exceed wgpu's own 5 s fence timeout, or it inherits the \
             very report this change exists to replace"
        );
    }
}
