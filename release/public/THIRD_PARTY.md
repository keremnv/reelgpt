## Gemma and media additions

- [Google Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) is the frozen foundation (Apache-2.0). The [cache script](infra/gemma/cache-local.sh) downloads the pinned files separately. The [Gemma lock](experiments/gemma/uv.lock) covers the separate runtime, including TorchVision and Pillow.
- The optional inbox uses the Whisper Small revision above and the root lock's `media` extra for RapidOCR. FFmpeg and ffprobe are installed separately.
- The B.3 evaluation used [Wikimedia Commons](https://commons.wikimedia.org/) and [AMI](https://groups.inf.ed.ac.uk/ami/corpus/). The release contains no source clips or transcripts from these studies.
- The optional [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) and [Meta Instagram API](https://developers.facebook.com/documentation/instagram-platform/webhooks/setup/) involve external services. No tunnel binary, credentials or account data are bundled.
