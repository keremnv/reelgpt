# Instagram feasibility

## 15 December 2026 · Can Kerem share directly to the pet?

The official interface can notify a receiving professional account of a shared Reel. The unresolved part is whether the pet can extract the actual content and use it for learning. The [local upload inbox](offline-pet.md#upload-videos-in-a-browser) works independently.

| What the sender does | Documented event | Test needed |
|---|---|---|
| Shares a Reel from the Instagram feed | An `ig_reel` attachment can include a title, URL and video ID. [Messaging changelog](https://developers.facebook.com/documentation/business-messaging/instagram-messaging/changelog) | Determine whether the reference returns a decodable video, a page, a preview or a permission error. |
| Sends a video file directly in a DM | The `messages` webhook lists `video` attachments with a payload URL. [Webhook payloads](https://developers.facebook.com/documentation/business-messaging/instagram-messaging/webhooks/) | Check content type, expiry, audio and whether FFmpeg can decode a test clip. |

The [Instagram Login messaging guide](https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-instagram-login/messaging-api/) describes URL-only generic shares. Treat Reel-specific metadata as optional. Neither document guarantees access to third-party video bytes. I could not verify that Meta permits continual adapter training on this data. Keep the initial experiment separate from the pet queue. Do not assume that receiving a URL or owning the receiving account resolves training rights.

### Run the receive-only test

The [local control panel](http://127.0.0.1:8770/) and webhook are separate processes from the pet inbox. The panel and webhook share one in-memory test session. Start a fresh two-hour session from the checkout with Python 3.11+ and the Cloudflare `cloudflared` binary on PATH or in `.local/ig/cloudflared`.

```bash
python3 -m reelgpt.instagram_live --tunnel
```

Without `--tunnel`, the webhook is local only. With it, a [temporary Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) relays incoming messages to port 8771. Only use an isolated account with consenting testers. Never tunnel port 8770 (settings) or 8765 (pet inbox).

1. Open [Meta Apps](https://developers.facebook.com/apps/) and choose the Instagram messaging use case. Under **Use cases → Customize → Instagram API**, choose **API setup with Unified login**. Our app requires a business portfolio here. Only connect a portfolio intended to own the app. Check the [Unified login webhook setup](https://developers.facebook.com/documentation/instagram-platform/webhooks/setup/) for current requirements.
2. In App settings → Basic, copy the App Secret into the local panel. The server holds it in memory to check incoming signatures. Keep credentials out of chat, files, screenshots and shell history.
3. Under **Configure webhooks**, copy the public callback URL and separate verify token from the panel. Verify, then select `messages`. A successful callback proves reachability only. Unified login uses a Business Integration System User access token and `graph.facebook.com` for account subscription. Follow the [account subscription instructions](https://developers.facebook.com/documentation/instagram-platform/webhooks/setup/) for the professional account. Keep the token outside this receiver. Meta lists Live status for app-user delivery. Use dashboard test events first where available. Confirm account access and review requirements before attempting real delivery or publishing an app.
4. From an eligible second account, DM an owned video file. Then share an owned Reel made with that same clip. Look for separate `video` and `ig_reel` events. The panel shows only category and field presence. No replies, raw payload files or pet updates are produced. The last 20 summaries and up to 128 message ID hashes are held in memory.
5. For an owned test clip, optionally choose **Check next attachment** just before each send. This applies to the next qualifying signed event from **any sender** for up to two minutes. The probe requests the first 4 KiB of an HTTPS Meta CDN link and follows no redirects. A container header alone cannot establish full playback, audio, long-term access or permission to train. If you see a web page or preview, treat share-to-learn as unresolved.
6. Stop the test with **Stop test** and remove the temporary webhook subscription in Meta. A new session needs a fresh callback URL and verify token. The offline `python -m reelgpt.instagram_probe` diagnostic remains available for synthetic payloads on stdin.

### Validation so far

Local tests cover challenge handling, signature rejection, replay deduplication, metadata redaction and bounded mock CDN reads. The live tunnel was reachable and blocked the private settings path. Real Instagram delivery and media access still need a connected app and account.

## Earlier feasibility notes

| Capability | Phase 0 assessment |
| --- | --- |
| Receive a forwarded Reel | Supported at the event level. Meta documents Instagram DM `messages` webhook attachments of type `ig_reel` with title, URL and video ID, and a separate `reel` type for Facebook Reels. Generic shares and Instagram post shares have distinct payloads. |
| Obtain media bytes | Unverified for third-party forwards. The shared URL/ID and message fields do not establish stable, downloadable video, a lifetime guarantee or general rights to retrieve media from other accounts. The Graph reference distinguishes message attachments and media shares. |
| Reply automatically | The Send API can respond to a person who initiated the DM, using their Instagram-scoped ID. Ordinary inbound messages open a 24-hour standard window. The optional Human Agent tag covers qualifying manual replies up to seven days, and ad-specific exceptions are irrelevant to ordinary forwarded Reels. |
| Run the recurring loop | Inbound → reply is feasible if approved. Training and replying hours or days later requires designing around the messaging window. A subsequent incoming DM can reopen it. Long-running adaptation and conversational response timing should be evaluated independently. |

Sources for the event, URL limitations, send permissions and window. [Meta messaging changelog](https://developers.facebook.com/documentation/business-messaging/instagram-messaging/changelog) · [Meta's Instagram API collection](https://www.postman.com/meta/instagram/documentation/6yqw8pt/instagram-api) · [Graph Message reference](https://developers.facebook.com/docs/graph-api/reference/v27.0/message)

## Account, permissions and review

Use an Instagram Business or Creator account. The earlier Instagram Login route, where offered, uses `graph.instagram.com`, an Instagram user token, `instagram_business_basic` and `instagram_business_manage_messages`. The Facebook Login route uses a Page-linked setup and a different token/permissions path. Configure the `messages` webhook in the app dashboard, subscribe the professional account, and use account/app roles for controlled tests. Group DM support is absent. For accounts the app operator does not own or manage, plan for Advanced Access and App Review. Confirm the exact permission access tier, business verification requirements, live-app settings and real-sender eligibility for the chosen app configuration in the dashboard before expanding beyond testers. Provide a review narrative and demonstration that cover the actual proposed data use. [Meta Instagram API collection](https://www.postman.com/meta/instagram/documentation/6yqw8pt/instagram-api) · [Meta Instagram Messaging](https://developers.facebook.com/documentation/business-messaging/instagram-messaging) · [Meta app review](https://developers.facebook.com/docs/app-review/)

## Data use and validation

Meta treats identifiers, messages and derived data obtained via its platform as Platform Data. Document the approved purpose, authorised access, retention, deletion path, user disclosure and security measures before collecting. Treat model adapters and derived data as potentially carrying training information. A user forwarding someone else's Reel does not provide demonstrated permission to train on its video, speech, music or likenesses. Confirm Meta's current terms and obtain explicit clarity that the approved use covers weight or adapter updates and derived checkpoint retention. Phase 0 could not retrieve a readable current Platform Terms page on the research connection, so the permissibility of that use remains unresolved. [Meta Platform Terms](https://developers.facebook.com/terms/) · [Developer Policies](https://developers.facebook.com/devpolicy/) · [Meta's data handling FAQ](https://developers.facebook.com/docs/resp-plat-initiatives/individual-processes/data-handling-questions/faqs/)

After permission and access are resolved, test with consenting accounts, owned or licensed media and a versioned API. Exercise an owned public Reel, a share with restricted visibility, a deleted share, and a direct video attachment. Record payload fields and media availability over time, and verify that a reply works within the standard window. Use synthetic/owned clips obtained directly for the initial learning tests. No accounts were connected and no live messages or media were collected in Phase 0.
