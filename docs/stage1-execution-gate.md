# Stage 1 execution · Data permissions gate

8 December 2026 · [Stage 1 audit](stage1-corpus.md) · [Modality protocol](stage1-modality-protocol.md) · [Learning baseline](stage1-learning-baseline.md) · [AWS plan](stage1-aws-execution.md) · [Decision 0003](decisions/0003-open-ended-learning.md)

**Gate 1 blocks the combined programme.** The fixed learning draft has one row with corroborating training permission evidence, against a minimum of 300. Eight of the 40 modality items have affirmative reuse evidence for some or all of the intended private diagnostic channels. The cleared set covers four planned visual cases after applying the protocol's named fallbacks, with zero cleared lower-dependence contrasts. The research windows require a frozen rights-verified input manifest. The gate remained open and AWS host expenditure was **USD 0**.

## What the rights evidence covers

Apply the licence to the specific work and rights holder, including any separately licensed content. CC BY permits copying and adaptation, including for machine learning when the applicable licensed rights cover the copies. Keep the work or clip title, creator, source and licence version/URL with the data and indicate extraction and changes. A valid CC grant is irrevocable while its terms are met. CC BY-SA also imposes ShareAlike if an adaptation is shared. Its effect on any particular derived artefact depends on what that artefact contains and how it is shared. CC0 is a waiver to the extent the rights holder can make it. None of these tools establishes permission for separate materials or rights the uploader does not control. [Creative Commons AI guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/legalcode.en)

The cleared scope below is private research processing of the specified channels in Virginia, with access-limited research retention and attribution for every retained copy. Keep original media transient for the job. Retain necessary diagnostic outputs and provenance privately, and review any original-media, source-text, subtitle, diagnostic or checkpoint release separately before sharing. Wikimedia file grants and the licensing of description and TimedText contributions are separate. Where a track or underlying work is unresolved, omit that specific use and preserve the omission in the manifest. Access restrictions and rights evidence were checked on the documented routes. [Commons reuse guide](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia) · [Wikimedia terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content) · [PeerTube publishing metadata](https://docs.joinpeertube.org/use/create-upload-video)

## Window B · Exact Common Pile draft

The two retained gzip shards matched their published audit digests. Applying the protocol's duration, metadata and nonblank-transcript rules yielded 11,179 candidates. The prescribed hash order and maximum of three per channel gave exactly 400 draft IDs from 262 channels. Their chronological ID digest matched the previous draft: `da28d0f36ec17dd700a9d608ba6838cc60961a9baf736c003d34caadb45f0ef2`. Each draft row has a dataset-recorded CC BY 4.0 label, publication date, video URL, channel ID, shard and local transcript digest. Those records are useful attribution evidence. The dataset authors flag misattributed or incorrect licences as possible. [Pinned shard audit](../results/stage1/audit.json) · [Common Pile licensing notes](https://huggingface.co/datasets/common-pile/youtube#license-issues)

| Exact draft outcome | Items | Decision |
|---|---:|---|
| Public trainability returned `All` | 1 | The exact title and official oEmbed publisher match the pinned Common Pile row. The transcript is creator-addressed speech. The combination of affirmative trainability, identification and archival CC BY metadata supports use of the retained transcript for this research. |
| Public trainability returned `None` | 399 | Hold. The endpoint returns the same value for inaccessible and missing items. A valid historical grant or independent public-domain basis could still support individual rows. No such independent evidence was established to the required scope for this group. |
| API failure or unqueried | 0 | All 400 answered with HTTP 200. |
| Available to build a schedule at this gate | **1 of 400** | **299 short of the minimum.** The row is a rights-reviewed candidate. No exposure schedule was frozen. |

The affirmative candidate is `PDoVNLVMNOA`, published by Dr. Nancy Li. Attribution would include the original source, creator, CC BY 4.0 and the Common Pile transcription/revision. Two official service-channel candidates were spot-checked as possible independent evidence. The source metadata matches official publishers, but the exact retained track and the scope of independent permission for the project have not been documented. The relevant U.S. public-domain rule applies to covered federal works under U.S. law. It does not provide a general international rights clearance for material on a service channel. These spot checks did not add rows. [Affirmative source](https://www.youtube.com/watch?v=PDoVNLVMNOA) · [Public status semantics](https://developers.google.com/youtube/data/reference/rest/v3/videoTrainability/get) · [17 USC §105](https://uscode.house.gov/us/usc/t17/s105/)

The result describes this fixed 400 and this review, not the complete Common Pile release. No new YouTube media or subtitles were acquired. Finding a new ready-to-train corpus or changing the minimum requires a separate research decision. Private evidence is in `.local/stage1-permissions/transcript-draft.json` and `.local/stage1-permissions/trainability-live.json`. Refresh time-dependent status evidence before relying on it.

## Window A · Exact retained pilot

The 40 items matched the historical pilot input lock. All 16 retained Wikimedia media files matched the current Commons file SHA-1. The source-file revisions and licence metadata were collected through the public MediaWiki API. All 24 PeerTube items returned 200 from the origin API and retained the same UUID and licence label and an offered file variant with the retained length. All reported public visibility and downloads enabled. Public metadata and file-size matches support identity. The pinned local SHA-256 still identifies the actual PeerTube bytes. Source manifests and historical snapshots were unchanged. [Pilot input lock](../results/stage1/pilot-inputs.json) · [Per-item sources](../results/stage1/pilot-observations.json)

**Clear** means the evidence supports the listed individual diagnostic use and required credit. The allowed input stays within existing protocol arms. **Hold** covers unclear rights or an unresolved underlying work, channel, version or relevant participant permission. The clips remain in the denominator.

| Item | Decision | Evidence and scope |
|---|---|---|
| pt-060 | Hold | Educational creator page uses a versionless ShareAlike label. Rights in the robot character and audiovisual assets were not resolved. |
| pt-048 | Hold | College channel, classroom recording, music/dance context and figures. The institutional post does not evidence the underlying recording permissions. |
| pt-031 | Hold | Uploader and attribution in the original title differ. Retained file is audio-only and the short sidecar has no separately documented grant in the metadata. |
| pt-005 | Hold | DINUM's official site links the presentation. The exact PeerTube upload uses the unversioned Attribution label. Confirm the licence link or the publisher's grant for the finished audiovisual asset. |
| pt-004 | Hold | The uploader explicitly describes the existing video as a rediscovered remix, with a link to unedited source. The repost's attribution label does not resolve the underlying rights. |
| pt-061 | Hold | Organiser account with a generic public-domain dedication. Check rights in independently embedded audio/video and the exact dedication. |
| pt-010 | Hold | Official Mon Master publication corroborates source identity. PeerTube provides unversioned Attribution and a separate caption track whose authority is unverified. |
| pt-033 | Hold | Creator identity is plausible. Exact licence version and any backing audio remain unverified. |
| pt-015 | Hold | Creator gameplay video includes a third-party game's audiovisual content and other players' speech. The public-domain label speaks to the upload. |
| pt-063 | Hold | The uploader's unversioned ShareAlike label covers its claim. The displayed ScratchJr assets require resolving the grant for the retained recording and frames. |
| pt-027 | **Clear** | ZDF's rights-holder page explicitly grants CC BY 4.0 for the same titled clip and lists the matching creators. Use the retained audio/video and narration for the existing diagnostic comparisons with full ZDF/Terra X credit. [ZDF source grant](https://schule.zdf.de/video/wann-tritt-der-klinische-tod-ein-creative-commons-clip-100) |
| pt-059 | Hold | Rights version and contents of screens from the school account procedure need review. |
| pt-035 | Hold | Upload carries a generic dedication and advertises music from an identified label. The sound recording and any incorporated samples require source-scope verification. |
| pt-026 | Hold | Performer channel and original lyrics are visible. Versionless ShareAlike and the recording/sidecar grants need confirmation. |
| pt-008 | Hold | The gameplay clip contains third-party game assets and a song-like soundtrack whose licence is unresolved. |
| pt-047 | Hold | Exact grant version and terms for the technical screen recording, map content and sidecar are unresolved. |
| pt-016 | Hold | Performer-authored lyrics are plausible. The track and the specific ShareAlike grant need evidence. |
| pt-034 | Hold | FSF's attribution and rights in the interview recording and captions are plausible. The granted version and retention scope for the interview remain unresolved. |
| pt-042 | Hold | Original audio-only sewing tutorial with a generic dedication. Exact dedication and any backing audio evidence remain unresolved. |
| pt-007 | Hold | Caption explicitly credits a Kevin MacLeod soundtrack. The versionless upload licence and separate soundtrack terms were not tied to this retained copy. |
| pt-043 | Hold | Original vlog appears to belong to the uploader. The exact grant version and retained subtitle track are unresolved. |
| pt-021 | Hold | Performer names and original lyrics are present. Confirm recording, sidecar and the exact ShareAlike grant. |
| pt-023 | Hold | Origin says CC BY-SA 4.0 and credits two authors. The recording/arrangement and audiovisual components need clearance for native audio work. |
| pt-012 | Hold | Origin description credits a Pixabay track. The platform's separate licence terms and this asset's rights were not verified for the intended extraction, independently of the upload label and Bulgarian sidecar. [Pixabay terms](https://pixabay.com/service/terms/) |
| wm-054 | Hold | Own-work CC BY-SA 4.0 file with an explicit personality-rights notice for the dancer. |
| wm-025 | **Clear** | Exact matched silent car animation, own-work declaration and CC BY-SA 4.0. Private visual diagnostics, with author credit and adaptation terms preserved. |
| wm-112 | Hold | Own-work CC BY-SA 4.0 verifies the camera work. The crowd audio and other incidental content remain unresolved. |
| wm-135 | Hold | Source documents a U.S. Air Force work and the file is labelled U.S. public domain. The proposed paired test also involves a separate TimedText contribution and participant speech. Resolve the contributor/track scope and packet-warning window first. |
| wm-073 | **Clear** | Exact CC0 own-work cat clip. Use the frames for private visual diagnostics. Background audio is outside this clearance. |
| wm-110 | **Clear** | Own-work CC BY-SA 4.0 silent recording, with creator attribution. Private visual and caption comparisons. Preserve the frame timestamp warning. |
| wm-042 | Hold | The creator's own-work file licence does not by itself resolve the depicted presentation material and spoken contribution. |
| wm-067 | Hold | Own-work folklore documentation. Rights in the recorded performance and soundtrack remain unresolved. |
| wm-013 | **Clear** | Original train recording with exact file match and CC BY-SA 4.0. Private visual and ambient-audio diagnostics with attribution. |
| wm-031 | **Clear** | Exact own-work CC0 recording of milk boiling over. Private visual and ambient-audio comparison. |
| wm-006 | Hold | Exact CC BY-SA 4.0 own-work recording. The museum visitor and recorded surrounding speech require review for reuse. |
| wm-092 | Hold | The Commons file shows CC BY 2.0, its description points to CC BY 3.0, and the work incorporates separate ESA/DLR/FU Berlin material. Verify underlying grants for the eight source images and preserve their attribution. [ESA imagery terms](https://photolibrary.esa.int/terms-and-conditions/) |
| wm-118 | Hold | Commons identifies a YouTube source and a CC BY label. Rights in the underlying performance and sound are unverified. |
| wm-045 | **Clear** | Exact silent file, identified Le Creuset source and a Commons review dated 28 December 2024 of the source CC BY licence. Use frames and text for private diagnostics, retaining Le Creuset credit and CC BY 3.0. |
| wm-024 | **Clear** | Exact silent own-work parallax recording under CC BY-SA 4.0. Private visual diagnostics with source attribution. |
| wm-055 | Hold | Own-work CC BY 4.0 covers the recording. The retained sound includes a station environment and a decode warning. Rights and usable intervals for an intact-audio condition remain unresolved. |

**Protocol impact.** The eight items above represent seven Wikimedia items and one PeerTube item. The existing visual candidate and fallback order yields `wm-073`, `wm-045`, `wm-031` and `wm-024`. None of the named lower-dependence visual contrasts cleared. Within the cleared audio subset, `pt-027` supplies verified spoken narration for an ASR check, with `wm-013` and `wm-031` as ambient cases. The cleared set leaves substantial gaps in speech, language and scene coverage. No new media was substituted. Live metadata and file-page revisions are recorded locally in `.local/stage1-permissions/peertube-live.json` and `.local/stage1-permissions/wikimedia-live.json`.

## Required decision

Supply or authorize a route to item-level rights evidence for the learning corpus, or approve a separately scoped learning corpus or study size. Decide whether to keep the two windows gated together, or authorize the cleared modality subset as a separately scoped run with its missing comparison cells disclosed. The alternative is to resolve the named contrast and audio rights first. Research worker packaging, GPU checkpoint recovery and the two windows remain pending under the ordered gates. The execution instruction's **USD 1.15 projected-host-spend stop** supersedes the earlier planning ceiling. No AWS resources or corpus snapshots were modified.
