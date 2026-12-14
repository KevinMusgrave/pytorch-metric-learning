# Development dependency assessments

Assessors: Codex (2026-10-26, 2026-10-28, and the 2026-11-08 certifi re-review)
and Claude (2026-10-29 re-review).
Scope: the exact versions in `uv.lock`.
These assessments do not authorize publication or establish CUDA acceptance.

## Build backend update (2026-12-14)

The build and development pins now use `setuptools==84.1.0`, the first fixed
release for [GHSA-xmj3-9gf7-h52w](https://github.com/pypa/setuptools/security/advisories/GHSA-xmj3-9gf7-h52w).
Its [PyPI wheel](https://pypi.org/pypi/setuptools/84.1.0/json) was published on
2026-10-19, beyond the 30-day admission window. The exact 84.0.0 assessment
below is historical; its active policy entry has been removed.

Codex reviewed the [official source comparison](https://github.com/pypa/setuptools/compare/v84.0.0...v84.1.0).
The runtime changes validate namespace package names and contain archive
extraction paths, with no new runtime dependencies or installation hooks.
The affected legacy `Wheel.install_as_egg` path remains unused: this repository
builds with `setuptools.build_meta` and installs dependency wheels through uv.
Adopting the aged fix removes the obsolete assessment without a release-age
exception. Only setuptools receives a later resolution cutoff; the other
dependency versions and their admission cutoff remain unchanged.

The 41 filelock findings remain covered by the exact non-exposure assessments
below. Review the common fixed release, 4.3.0, from 2026-12-22; the earliest
current assessment expiry is 2027-01-03. No reachable vulnerability is accepted.

## Filelock reassessment (2026-12-14)

Codex reviewed the 27 newly reported advisories for the unchanged
`filelock==4.0.3` lock entry against the current GitHub advisory records and the
installed filelock and PyTorch 2.14.0 sources. Each exact finding is retained as
`not-affected` through 2027-01-13 in `.code-polishy.json`.

The repository has no direct filelock caller. A search of the complete installed
Python environment finds external callers only in PyTorch's synchronous lock
wrapper, Inductor cache, and debug code. They select `FileLock`, which resolves
to `UnixFileLock` on macOS/Linux and `WindowsFileLock` on Windows. None selects
SQLite, strict-soft, soft reader/writer, marker, lease, or asynchronous locks.
Importing those classes through filelock's package initializer does not acquire
a lock or enable their vulnerable operations. Native `flock` is available on
the reviewed POSIX filesystems; the `ENOSYS` soft fallback is not selected.

The native Unix finding requires another local account to precreate a predictable
lock file in a shared writable directory and unlink it during a hold. The local
macOS temporary directory is mode 0700, with Inductor's default cache beneath it.
Hosted CI uses fresh single-tenant runners. CUDA verification uses a disposable
single-tenant Runpod container. The native Windows finding requires a different
local process with read access to a lock file to hold an opportunistic lock;
that attacker is absent from the Windows runner. Tests use eager execution,
including the compile contract's `backend="eager"`. No shared compiler-cache
location or external lock path is configured. These conclusions cover the
reviewed development, CI, and verification environments, not arbitrary consumer
applications.

| Advisory                                                                 | Affected API                                         | Reported impact                                                                            |
| ------------------------------------------------------------------------ | ---------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| [GHSA-22wc-j8c9-7gxg](https://github.com/advisories/GHSA-22wc-j8c9-7gxg) | `ReadWriteLock`                                      | ReadWriteLock can overwrite victim-owned files through a directory swap                    |
| [GHSA-386w-3w6q-9c53](https://github.com/advisories/GHSA-386w-3w6q-9c53) | `UnixFileLock`                                       | FileLock on Unix lets two processes hold one lock after another user removes the lock file |
| [GHSA-57mc-wxv7-332q](https://github.com/advisories/GHSA-57mc-wxv7-332q) | `WindowsFileLock`                                    | Read-handle oplock stalls unrelated async tasks on Windows                                 |
| [GHSA-5qxg-3g64-7g62](https://github.com/advisories/GHSA-5qxg-3g64-7g62) | `ReadWriteLock`                                      | Shared-directory entries delay read-write locks beyond timeout                             |
| [GHSA-6hxh-7x44-pwfg](https://github.com/advisories/GHSA-6hxh-7x44-pwfg) | `SoftFileLock, MarkerSoftFileLock, or SoftFileLease` | Windows read-handle oplock holds stale soft-lock recovery past timeout                     |
| [GHSA-6w8w-m5rc-xhvp](https://github.com/advisories/GHSA-6w8w-m5rc-xhvp) | `StrictSoftFileLock`                                 | Mixed strict and soft locks can overlap after foreign sentinel removal                     |
| [GHSA-7mx6-8qvh-pvc4](https://github.com/advisories/GHSA-7mx6-8qvh-pvc4) | `SoftReadWriteLock`                                  | Linux overflow UID can admit attacker-owned lock trees                                     |
| [GHSA-8f2v-28m2-26xx](https://github.com/advisories/GHSA-8f2v-28m2-26xx) | `StrictSoftFileLock`                                 | Temporary-directory exhaustion can expose files through strict lock publication            |
| [GHSA-8gxc-gmm5-cjc4](https://github.com/advisories/GHSA-8gxc-gmm5-cjc4) | `asynchronous lock release`                          | Failed async release can unlock under a later holder                                       |
| [GHSA-c7vg-7rqj-fjhq](https://github.com/advisories/GHSA-c7vg-7rqj-fjhq) | `AsyncSoftReadWriteLock`                             | Untrusted lock waits can stall release of private async locks                              |
| [GHSA-cx2x-xp53-fq3w](https://github.com/advisories/GHSA-cx2x-xp53-fq3w) | `AsyncReadWriteLock`                                 | Failed async lock construction disables fork resets for other locks                        |
| [GHSA-f37p-fqrx-f498](https://github.com/advisories/GHSA-f37p-fqrx-f498) | `StrictSoftFileLock`                                 | Read-only oplock can hold strict lock acquisition past its timeout                         |
| [GHSA-f65c-c2qh-wf3m](https://github.com/advisories/GHSA-f65c-c2qh-wf3m) | `StrictSoftFileLock`                                 | Planted claims delay bounded StrictSoftFileLock acquires                                   |
| [GHSA-fff3-xpx8-wvvv](https://github.com/advisories/GHSA-fff3-xpx8-wvvv) | `SoftReadWriteLock`                                  | SoftReadWriteLock admits overlapping writers after directory inode reuse                   |
| [GHSA-fmp2-7mgr-gp5h](https://github.com/advisories/GHSA-fmp2-7mgr-gp5h) | `SoftFileLock, MarkerSoftFileLock, or SoftFileLease` | Planted Windows path prevents private soft-lock recovery                                   |
| [GHSA-gqj6-5294-r46r](https://github.com/advisories/GHSA-gqj6-5294-r46r) | `StrictSoftFileLock`                                 | Strict soft lock can chmod unrelated directory                                             |
| [GHSA-h4mc-mqxc-5vrm](https://github.com/advisories/GHSA-h4mc-mqxc-5vrm) | `SoftFileLock, MarkerSoftFileLock, or SoftFileLease` | Soft locks admit overlapping holders with a foreign procfs mount                           |
| [GHSA-hjx8-83j4-9x3q](https://github.com/advisories/GHSA-hjx8-83j4-9x3q) | `ReadWriteLock`                                      | ReadWriteLock can delete a private file from a leftover SQLite journal                     |
| [GHSA-j77v-qg7h-37qr](https://github.com/advisories/GHSA-j77v-qg7h-37qr) | `SoftReadWriteLock`                                  | SoftReadWriteLock timeout overrun on growing generation log                                |
| [GHSA-jcqr-c9r9-vgjh](https://github.com/advisories/GHSA-jcqr-c9r9-vgjh) | `StrictSoftFileLock`                                 | Read-only local account can stall strict lock acquisition on Windows                       |
| [GHSA-jw9g-h6rh-jp8v](https://github.com/advisories/GHSA-jw9g-h6rh-jp8v) | `SoftReadWriteLock`                                  | SoftReadWriteLock admits overlapping writers through a moved writable tree                 |
| [GHSA-q5j8-xrw5-8mhf](https://github.com/advisories/GHSA-q5j8-xrw5-8mhf) | `StrictSoftFileLock`                                 | Writable strict sentinel can admit a soft lock beside its holder                           |
| [GHSA-qg3h-xpfc-449f](https://github.com/advisories/GHSA-qg3h-xpfc-449f) | `ReadWriteLock`                                      | Crafted lock database delays free ReadWriteLock acquisition                                |
| [GHSA-qhq2-c99f-cqjv](https://github.com/advisories/GHSA-qhq2-c99f-cqjv) | `StrictSoftFileLock`                                 | Read-only handles can strand strict lock claims on Windows                                 |
| [GHSA-v72p-9mx4-gh3c](https://github.com/advisories/GHSA-v72p-9mx4-gh3c) | `ReadWriteLock`                                      | ReadWriteLock write holds overlap on read-only SQLite header                               |
| [GHSA-vggp-mrgc-7g8j](https://github.com/advisories/GHSA-vggp-mrgc-7g8j) | `ReadWriteLock`                                      | ReadWriteLock write holds overlap after WAL header race                                    |
| [GHSA-x3f4-g3q6-f985](https://github.com/advisories/GHSA-x3f4-g3q6-f985) | `SoftReadWriteLock`                                  | SoftReadWriteLock heartbeat overwrites victim-owned files after inode reuse                |

Source references: [PyTorch's wrapper](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/utils/_filelock.py),
[compiler cache](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/_inductor/runtime/caching/implementations.py),
[cache path](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/_inductor/runtime/cache_dir_utils.py),
and filelock's [platform selection](https://github.com/tox-dev/filelock/blob/4.0.3/src/filelock/__init__.py)
and [native Unix acquisition](https://github.com/tox-dev/filelock/blob/4.0.3/src/filelock/_unix.py).

[PyPI records](https://pypi.org/pypi/filelock/4.3.0/json) date the 4.3.0 wheel to
2026-11-22, so the common fix reaches the 30-day admission window on 2026-12-22.
The narrower Unix fix, 4.2.12, was uploaded on 2026-11-18 and is also younger
than 30 days at this review. With the affected APIs and attacker-controlled
paths absent, retaining the aged dependency avoids fresh-code risk without
accepting reachable harm. Review the official fixed release after December 22;
reassess before enabling any listed API, shared untrusted lock directory, or
multi-tenant compilation. No release-age exception or risk acceptance is added.

## Filelock reassessment (2026-12-04)

Codex rechecked the eleven expired moderate/high assessments against the current
GitHub advisory records and the installed `filelock==4.0.3` and `torch==2.14.0`
sources. Their exact advisory IDs remain in `.code-polishy.json`; this review
renews only those entries through 2027-01-03 UTC.

The library, tests, executable recipes, and release scripts do not import
filelock. PyTorch's lock wrapper, compiler cache, and debug callers select
`FileLock`, which resolves to `UnixFileLock` on macOS/Linux and
`WindowsFileLock` on Windows. No enabled caller selects the SQLite
`ReadWriteLock`, strict-soft, soft reader/writer, marker, or lease APIs covered
by the other advisories. The compilation regression uses the `eager` backend;
it does not enable Inductor compilation or a shared compiler cache.

The native Unix advisory GHSA-69hj-f68j-2879 requires another local account to
replace or hard-link files onto a lock path. The local temporary directory is
mode 0700, and CI uses ephemeral single-tenant hosted runners. GPU verification
uses a disposable single-tenant host. The Windows ACL advisory
GHSA-8mx5-7m5m-r77g likewise lacks an untrusted local account in the reviewed
Windows CI environment. Native locks remain available; no `ENOSYS` soft-lock
fallback is enabled. These environment-specific conclusions do not claim that
filelock is safe in arbitrary applications or shared compiler caches.

The exact findings therefore remain `not-affected`. Retain the aged lock rather
than changing an unused vulnerable API during a numerical bug-fix release.
Review the official fixed version at the next dependency update. Enabling any
affected lock API, a shared untrusted cache, or multi-tenant compilation
invalidates this assessment and requires a new review before use.

## Certificate trust

[uv GHSA-hq85-5cpj-mr62](https://github.com/astral-sh/uv/security/advisories/GHSA-hq85-5cpj-mr62)
describes compromised intermediate CA keys under the emSign ECC Root CA - G3.
An on-path attacker with one of those keys can impersonate HTTPS origins.
uv uses its bundled roots for package acquisition, an enabled security-sensitive
path. The separate certifi advisory is assessed below against the actual
documentation plugin configuration.

Admit `uv==0.13.4` through 2026-11-19.
This exact release was uploaded on 2026-10-20 and removes the affected trust.
There is no aged fixed release. Disabling TLS verification is unacceptable.
Switching every client to an independently maintained custom trust bundle would
add a second security maintenance responsibility and would require proving the
affected root absent on every development and CI host.

The uv
[fix](https://github.com/astral-sh/uv/pull/22760) updates
`webpki-root-certs` from 1.0.9 to 1.0.10. Its release also changes preview wheel
variant validation; that preview is not enabled here. The broader uv release
contains resolver and credential-handling changes, so a clean security scan
alone does not establish its safety. Exact artifact hashes, frozen resolution,
disabled dependency builds, and normal lock/install verification limit the
admission. Continuing to trust a CA with compromised keys while downloading
executable dependencies is the greater risk during the remaining 24 days.

## Retained aged dependencies

The following advisories remain visible under exact `not-affected` assessments.
Claude re-verified every row on 2026-10-29 against the unchanged lock: no
repository source calls filelock, Requests, or setuptools' egg installer;
`mkdocs.yml` enables none of the Requests-using plugins; PyTorch 2.14.0 callers
are unchanged. Expiry
follows the policy's severity limits from that review: low findings 2027-01-27,
moderate and high findings 2026-11-28, and certifi's critical finding
2026-11-05. The certifi reassessment below renews only that finding through
2026-11-15. Repeat the certifi check weekly, and within seven days before a
release tag, until 2026-11-19. On that date the fixed certifi release and uv
0.13.4 both reach 30 days: update the lock to certifi 2026.10.19 and remove the
certifi and uv assessments, because unused assessments fail the policy check.
Reassess before adding the affected APIs or deployment modes.

| Dependency        | Advisory                                 | Enabled path and absent prerequisite                                                                                                                                                                                                                                                                                                         |
| ----------------- | ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| filelock 4.0.3    | GHSA-v4x8-3wr5-3wq8, GHSA-9vhv-jxww-xfm5 | PyTorch's `torch.utils._filelock.FileLock` wraps `filelock.FileLock`. On supported Mac/Linux hosts it selects `UnixFileLock`; Windows selects `WindowsFileLock`. The SQLite-backed `ReadWriteLock` APIs are not used.                                                                                                                        |
| filelock 4.0.3    | GHSA-567q-5qvw-pf92                      | The affected Windows `SoftFileLock` path is not selected by those callers. No repository source calls it directly.                                                                                                                                                                                                                           |
| setuptools 84.0.0 | GHSA-xmj3-9gf7-h52w                      | The build uses `setuptools.build_meta`; uv installs dependency wheels. There is no `setup_requires`, egg installation, or call to `Wheel.install_as_egg`, which consumes the malicious namespace metadata.                                                                                                                                   |
| certifi 2026.7.22 | GHSA-6q48-6c7w-9gw2                      | Requests enters the graph through MkDocs Material. Inspection of its 9.7.7 wheel finds Requests calls only in the info, privacy, and social plugins; none is enabled in `mkdocs.yml`. The library makes no network requests, and package acquisition uses the separately patched uv. No enabled caller uses certifi's affected trust bundle. |

The source evidence includes PyTorch
[FileLock](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/utils/_filelock.py),
[Inductor callers](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/_inductor/codecache.py),
filelock's [platform selection](https://github.com/tox-dev/filelock/blob/4.0.3/src/filelock/__init__.py),
and setuptools' [legacy wheel installer](https://github.com/pypa/setuptools/blob/v84.0.0/setuptools/wheel.py).

For certifi, the official 2026.10.19 wheel fixes the trust problem and reaches
30 days on 2026-11-19. Its verified comparison with 2026.7.22 changes only
`cacert.pem` and the version declaration, removing the advisory's emSign ECC
Root CA - G3. Because the affected client is not enabled here, retain the aged
release until then instead of admitting a fresh package unnecessarily. Enabling
any of the named MkDocs plugins or adding a Requests caller invalidates this
assessment and requires review before use.

## Certificate trust reassessment (2026-11-08)

Codex re-reviewed the exact locked certifi 2026.7.22 against
[GHSA-6q48-6c7w-9gw2](https://github.com/advisories/GHSA-6q48-6c7w-9gw2).
The attack requires an on-path adversary with a compromised intermediate key
and an enabled HTTPS client that verifies its peer with certifi's affected roots.
The lock reaches certifi through Requests 2.34.2 and MkDocs Material 9.7.7.

The installed Material source calls `requests.get` only from the info, privacy,
and social plugins. Loading this repository's MkDocs configuration resolves
only `material/search`; those three callers remain disabled. The library,
tests, scripts, benchmark tools, and executable documentation recipes contain
no Requests, urllib3, or certifi HTTPS caller. Dependency acquisition uses the
separately patched uv 0.13.4. Thus no enabled client reaches the affected trust
decision, and the exact finding remains `not-affected` through 2026-11-15 UTC.

The official
[certifi 2026.10.19 metadata](https://pypi.org/pypi/certifi/2026.10.19/json)
places its wheel upload on 2026-10-20. It remains younger than the 30-day
admission window. With the vulnerable caller disabled, retaining the aged
dependency avoids admitting fresh code without a reachable security benefit.
Review again by November 15 and update once the fix reaches 30 days on
November 19. Enabling any of those plugins or another certifi-backed HTTPS
client invalidates this assessment. Other advisory assessments are unchanged.

## Filelock local filesystem advisories

Assessor: Codex. Reviewed: 2026-10-28; re-reviewed by Claude on 2026-10-29.
These additional assessments cover `filelock==4.0.3` in the frozen development
environment and expire on the severity-limited dates above.
The advisories were published on 2026-10-28; the resolved dependency did not
change. Their prerequisites were checked against the installed filelock and
PyTorch 2.14.0 sources, repository callers, CI configuration, and local cache
permissions.

The library, tests, and recipes do not call filelock directly. Installed
callers are PyTorch's compiler cache and debug code, which select `FileLock`,
not the SQLite, strict-soft, or soft-reader/writer classes. The reviewed
macOS and Linux filesystems support native `flock`, and Windows uses
`WindowsFileLock`; the `ENOSYS` soft fallback is not selected. Ordinary tests
and CI benchmarks use eager execution and create no filelock lock files.
Compiled benchmarks on the reviewed Mac use the default Inductor cache below
the user's mode-0700 temporary directory. Other local accounts cannot replace
its lock paths. CI uses ephemeral single-tenant GitHub-hosted Linux, macOS,
and Windows runners; GPU acceptance uses a disposable Linux pod with no
untrusted local accounts.

| Advisory            | Affected API or prerequisite absent from this environment                                                                                        |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| GHSA-fj95-fr6c-h845 | `SoftReadWriteLock` holder-record refresh; this API is not called.                                                                               |
| GHSA-j8f7-rjxc-mr56 | SQLite `ReadWriteLock` symlink resolution; this API is not called.                                                                               |
| GHSA-m462-7rxw-wvpg | `StrictSoftFileLock` protocol-directory traversal; this API is not called.                                                                       |
| GHSA-9j6q-wvj5-jgjg | Soft-lock writability checks under attacker-controlled paths; no soft-lock caller or fallback is enabled.                                        |
| GHSA-69hj-f68j-2879 | Native Unix locks can truncate a file planted at the lock path. The reviewed cache directories are not writable by untrusted accounts.           |
| GHSA-8mx5-7m5m-r77g | Windows lock ACL inheritance; the Windows CI suite creates no lock file, its runner has no other local account, and SQLite locks are not called. |
| GHSA-6627-m3xw-93mp | Writable strict-soft claim directories; this API is not called.                                                                                  |
| GHSA-fq56-3cx3-fjxp | Soft-lock stale-record inode reuse; no soft-lock caller or fallback is enabled.                                                                  |
| GHSA-9c4x-gm8v-wgc4 | Adoption of attacker-owned strict-soft or soft-reader/writer protocol directories; neither API is called.                                        |
| GHSA-rfpc-qcw5-3pc4 | Forged soft-lock holder records; no soft-lock caller or fallback is enabled.                                                                     |
| GHSA-cwqr-hh33-gh44 | Crafted SQLite lock databases; this API is not called.                                                                                           |

The exact advisory URLs are retained with each assessment in
`.code-polishy.json`. Additional source references are PyTorch's
[cache implementation](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/_inductor/runtime/caching/implementations.py)
and [cache paths](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/_inductor/runtime/cache_dir_utils.py),
and filelock's [native Unix implementation](https://github.com/tox-dev/filelock/blob/4.0.3/src/filelock/_unix.py).

These findings are not a claim that filelock 4.0.3 is safe in arbitrary consumer
applications. Reassess before enabling compiled execution on Windows or shared
hosts, soft-lock APIs, compiler caches writable by untrusted users, shared-user
GPU hosts, or a filesystem without native `flock`. Keep compilation caches private on such
hosts. Filelock 4.2.1 fixes this set and was published on 2026-10-17; review
that release or a later aged fix from 2026-11-16. No early-release admission is
needed while the affected inputs and APIs remain absent.

## CUDA metadata coverage

PyTorch's Linux dependency resolves `cuda-toolkit==13.0.3.0`. PyPI's version
endpoint accepts that equivalent version but reports `info.version` as
`13.0.3`, with wheel `cuda_toolkit-13.0.3.0-py2.py3-none-any.whl` published on
2026-04-14. See the
[authoritative metadata](https://pypi.org/pypi/cuda-toolkit/13.0.3.0/json).
Code Polishy 0.31.3 reported a missing exact release timestamp for the lock's
spelling. Code Polishy 0.31.4 matches the PEP 440 version identity, and the
online supply-chain check passed on 2026-10-27 UTC with the existing lock and
assessments. No exception is needed for this release. The dependency is
Linux-only and is not installed in the Mac CPU environment; metadata acceptance
does not establish CUDA runtime verification.

## Removed logging dependencies

Removing the trainer/logging integration removed record-keeper, TensorBoard,
absl-py, grpcio, protobuf, tensorboard-data-server, and Werkzeug from `uv.lock`.
The exact Werkzeug advisory assessment was removed with the dependency. This
reduces the installed surface rather than adding an advisory exemption.

## Removed dataset and evaluation dependencies

Removing the dataset adapters, testers, and model inference wrapper removed
Pillow, torchvision, and tqdm from `uv.lock`. The Pillow 13.0.0 release-age
admission existed only because dataset image decoding reached its native
codecs; it was removed with the dependency. SciPy is no longer a direct
dependency: the large-margin softmax coefficients use exact integer binomials.
scikit-learn, and through it SciPy, remains only in the optional `clustering`
extra and the development group for NMI/AMI tests.

## Documentation math renderer

The documentation site loads MathJax 3.2.2 (Apache-2.0), published to npm on
2022-06-08, from
`https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js`. The npm
tarball matches its registry integrity
`sha512-Bt+SSVU8eBG27zChVewOicYs7Xsdt40qm4+UpHyX7k0/O9NliPc+x77k1/FEsPsjKPZGJvtRZM1vO+geW0OhGw==`,
and the CDN file is byte-identical to that tarball's `es5/tex-mml-chtml.js`.
`overrides/main.html` pins the script with SHA-384 subresource integrity, so a
changed CDN file is refused by the browser.

MathJax 4 was not selected: it loads font data as additional scripts that the
page cannot pin with integrity hashes. Version 3 uses its default
configuration, which typesets the `arithmatex` output of `pymdownx.arithmatex`.
Its TeX `autoload` extension would fetch further scripts from the same
version-pinned CDN path, without integrity hashes, only for macros outside the
bundled packages. The rendered-page check records which network requests the
documented equations make.

MathJax runs in readers' browsers over documentation authored in this
repository; no build or test step executes it. The uv lock and Code Polishy
supply-chain checks do not cover this browser asset, so update it by repeating
this verification.

## Certificate trust reassessment (2026-11-16)

Codex re-reviewed the exact locked certifi 2026.7.22 against
[GHSA-6q48-6c7w-9gw2](https://github.com/advisories/GHSA-6q48-6c7w-9gw2).
The prerequisite remains an enabled HTTPS verifier using the affected root,
together with an on-path attacker holding a compromised intermediate key.

The [source-only inspection](https://github.com/Afloat16/geoopt/actions/runs/43827559598)
downloaded the exact Material 9.7.7 wheel named in `uv.lock`, verified its
SHA-256, and read its source without installing or executing it. The only
Requests callers are still `material/plugins/info/plugin.py`,
`material/plugins/privacy/plugin.py`, and `material/plugins/social/plugin.py`.
The current `mkdocs.yml` enables none of these plugins and has no inherited
configuration or custom Python hook. Python imports in `src`, `tests`,
`scripts`, `benchmarks`, and `docs/recipes` include no Requests, urllib3,
or certifi client. Package acquisition continues to use patched uv 0.13.4.

Retain the exact `not-affected/unreachable` assessment through November 19.
The documented 2026.10.19 fix reaches the 30-day admission window then;
enabling an affected client before that date invalidates this assessment.
The affected roots remain in the installed development dependency, so this
finding is not a claim about arbitrary consumer applications.

## Certificate trust resolution (2026-11-21)

The frozen development environment now uses certifi 2026.10.18, the first fixed
version listed by [GHSA-6q48-6c7w-9gw2](https://github.com/advisories/GHSA-6q48-6c7w-9gw2).
[PyPI metadata](https://pypi.org/pypi/certifi/2026.10.18/json) records the wheel
upload on 2026-10-18, beyond the normal 30-day admission window. The
[upstream comparison](https://github.com/certifi/python-certifi/compare/2026.07.22...2026.10.18)
removes 104 lines from the certificate bundle; the package version and packaging
metadata changes introduce no runtime dependency. The exact frozen lock admits
this one package update. Earlier disabled-client assessments above are historical
and no longer needed; the expired certifi assessment is removed.

The retained uv 0.13.4 wheels were uploaded on 2026-10-20 according to
[PyPI metadata](https://pypi.org/pypi/uv/0.13.4/json). They now satisfy the normal
admission window, so the expired `uv-compromised-root` release-age assessment
is removed without changing the uv pin. Dependency review validates the aged
inputs and the remaining exact advisory assessments before frozen installation.
