# Release validation

These checks validate the portable integration, not task success rates. No new benchmark policy campaign was run for this release.

| Check | Result | Limit |
|---|---|---|
| Reset, RGB-D cameras, forward kinematics, bounded hold-action replay | 29 cases passed: all 10 label-memory test starts plus one start from each other single-arm task | Does not establish all 200 starts or all task-specific policy cues |
| Label-memory public description | Exact text parity at all ten starts | Other tasks require rule/description review |
| Live Codex transport | Two calls passed; same episode session, one image upload and one duplicate reference | Connectivity/cache test, not task solving |
| Direct API HTTP/SSE test | Images, native tool-call follow-up, cache usage and reasoning-token accounting passed against a local mock | No paid external API call was made |
| Full runner with mock API | Gateway, simulator, sandbox, three-call cap, recording and independent replay passed | Synthetic tool responses; no policy-performance claim |
| Visual comparison | Camera calibration matches; tiny raster/JPEG differences observed in a comparison with archived previews | No bit-identical rendering claim across runtimes |
| Dual arm | Not evaluated | See the porting guide; executable release remains single-arm |

Reports contain only reviewed validation metadata. Credentials, session identifiers, private model traces and successful demonstration programs are excluded.

The full installation script has not been exercised from an empty machine: simulator and agent validation used existing environments matching the recorded versions. Users should run preflight after installation and report dependency/platform failures separately from policy failures.
