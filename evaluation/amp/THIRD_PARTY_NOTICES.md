# Third-party components

- AMP: Apple AIML Research, https://github.com/apple-aiml-research/ml-amp, pinned commit in `provenance.json`. Setup downloads upstream separately; its LICENSE and ACKNOWLEDGEMENTS remain in that checkout. The API subclass and context-headroom adapter extend upstream interfaces. This integration is not endorsed by Apple.
- Robosuite and its assets: already distributed in `test scene example`; see `test scene example/licenses/ROBOSUITE-LICENSE.txt` and repository asset provenance. MuJoCo is installed as a dependency, not redistributed here.
- Enhanced XML/visual textures: HorizonLogic's existing appearance-only scene packages. Six deduplicated textures are included; robot and task assets reference the existing published checksum-indexed bundle. No physics assets were replaced.
- Codex: installed by the user. No executable, access entitlement, credential or private session is redistributed.
