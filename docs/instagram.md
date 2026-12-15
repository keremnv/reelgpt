# Instagram feasibility

## 15 December 2026 · Can Kerem share directly to the pet?

The official interface can notify a receiving professional account of a shared Reel. The unresolved part is whether the pet can extract the actual content and use it for learning. The [local upload inbox](offline-pet.md#upload-videos-in-a-browser) works independently.

| What the sender does | Documented event | Test needed |
|---|---|---|
| Shares a Reel from the Instagram feed | An `ig_reel` attachment can include a title, URL and video ID. [Messaging changelog](https://developers.facebook.com/documentation/business-messaging/instagram-messaging/changelog) | Determine whether the reference returns a decodable video, a page, a preview or a permission error. |
| Sends a video file directly in a DM | The `messages` webhook lists `video` attachments with a payload URL. [Webhook payloads](https://developers.facebook.com/documentation/business-messaging/instagram-messaging/webhooks/) | Check content type, expiry, audio and whether FFmpeg can decode a test clip. |

The [Instagram Login messaging guide](https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-instagram-login/messaging-api/) describes URL-only generic shares. Treat Reel-specific metadata as optional. Neither document guarantees access to third-party video bytes. I could not verify that Meta permits continual adapter training on this data. Keep the initial experiment separate from the pet queue. Do not assume that receiving a URL or owning the receiving account resolves training rights.

### Shortest live test

1. Use a dedicated Creator or Business inbox that the operator controls. Configure Instagram Login and the two messaging permissions below, with a role-enabled tester. Standard Access is the starting point for owned accounts. Check the tester roles in the [messaging guide](https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-instagram-login/messaging-api/).
2. Subscribe the account to `messages` on a dedicated [HTTPS webhook](https://developers.facebook.com/docs/graph-api/webhooks/getting-started). Keep the local upload port private. Validate the callback challenge and request signatures before interpreting events. Do not log message bodies, identifiers or URLs.
3. Send the same owned test video twice, once as a file and once as a shared Reel. Compare event shapes, then check retrieval of the owned clip through the authorised interface. Test whether the audio and visible text in each version survive. If the share only returns a web page, native share-to-learn remains unproven.
4. For offline inspection, pipe a synthetic envelope into `python -m reelgpt.instagram_probe`. It reports attachment categories and field presence. It ignores echoes and flags unsupported or deleted messages. It does not authenticate requests, follow URLs, store messages or start training. No Instagram account has been connected or messages sent during this check.

## Earlier feasibility notes

| Capability | Phase 0 assessment |
| --- | --- |
| Receive a forwarded Reel | Supported at the event level. Meta documents Instagram DM `messages` webhook attachments of type `ig_reel` with title, URL and video ID, and a separate `reel` type for Facebook Reels. Generic shares and Instagram post shares have distinct payloads. |
| Obtain media bytes | Unverified for third-party forwards. The shared URL/ID and message fields do not establish stable, downloadable video, a lifetime guarantee or general rights to retrieve media from other accounts. The Graph reference distinguishes message attachments and media shares. |
| Reply automatically | The Send API can respond to a person who initiated the DM, using their Instagram-scoped ID. Ordinary inbound messages open a 24-hour standard window. The optional Human Agent tag covers qualifying manual replies up to seven days, and ad-specific exceptions are irrelevant to ordinary forwarded Reels. |
| Run the recurring loop | Inbound → reply is feasible if approved. Training and replying hours or days later requires designing around the messaging window. A subsequent incoming DM can reopen it. Long-running adaptation and conversational response timing should be evaluated independently. |

Sources for the event, URL limitations, send permissions and window. [Meta messaging changelog](https://developers.facebook.com/documentation/business-messaging/instagram-messaging/changelog) · [Meta's Instagram API collection](https://www.postman.com/meta/instagram/documentation/6yqw8pt/instagram-api) · [Graph Message reference](https://developers.facebook.com/docs/graph-api/reference/v27.0/message)

## Account, permissions and review

Use an Instagram Business or Creator account and evaluate Instagram Login first. It uses `graph.instagram.com`, an Instagram user token, `instagram_business_basic` and `instagram_business_manage_messages`. The Facebook Login route uses a Page-linked setup and a different token/permissions path. Configure the `messages` webhook in the app dashboard, subscribe the professional account, and use account/app roles for controlled tests. Group DM support is absent. For accounts the app operator does not own or manage, plan for Advanced Access and App Review. Confirm the exact permission access tier, business verification requirements, live-app settings and real-sender eligibility for the chosen app configuration in the dashboard before expanding beyond testers. Provide a review narrative and demonstration that cover the actual proposed data use. [Meta Instagram API collection](https://www.postman.com/meta/instagram/documentation/6yqw8pt/instagram-api) · [Meta Instagram Messaging](https://developers.facebook.com/documentation/business-messaging/instagram-messaging) · [Meta app review](https://developers.facebook.com/docs/app-review/)

## Data use and validation

Meta treats identifiers, messages and derived data obtained via its platform as Platform Data. Document the approved purpose, authorised access, retention, deletion path, user disclosure and security measures before collecting. Treat model adapters and derived data as potentially carrying training information. A user forwarding someone else's Reel does not provide demonstrated permission to train on its video, speech, music or likenesses. Confirm Meta's current terms and obtain explicit clarity that the approved use covers weight or adapter updates and derived checkpoint retention. Phase 0 could not retrieve a readable current Platform Terms page on the research connection, so the permissibility of that use remains unresolved. [Meta Platform Terms](https://developers.facebook.com/terms/) · [Developer Policies](https://developers.facebook.com/devpolicy/) · [Meta's data handling FAQ](https://developers.facebook.com/docs/resp-plat-initiatives/individual-processes/data-handling-questions/faqs/)

After permission and access are resolved, test with consenting accounts, owned or licensed media and a versioned API. Exercise an owned public Reel, a share with restricted visibility, a deleted share, and a direct video attachment. Record payload fields and media availability over time, and verify that a reply works within the standard window. Use synthetic/owned clips obtained directly for the initial learning tests. No accounts were connected and no live messages or media were collected in Phase 0.
