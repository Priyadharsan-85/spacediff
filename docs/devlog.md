# Devlog

Three lines a day: what I did, what I learned, what's next. Future-you (and recruiters) will love this.

## 2026-12-18 — Day 0: repo started

- **Did:** scaffolded the repo — `scan.py` pipeline, Three.js + Spark viewer, synthetic before/after test scenes.
- **Learned:** a 3DGS `.ply` stores per-splat position, colour (spherical harmonics), opacity, scale and rotation.
- **Next:** install COLMAP + Brush, record the first real scan.

## 2026-12-18 — Week 2: search a room with words

- **Did:** SAM 2.1 masks + SigLIP 2 embeddings on 20 keyframes, lifted to 3D by projecting splats into each photo (depth-tested), grouped into objects with union-find; FastAPI search + viewer box/fly-to. Synthetic rooms: **3/3 top-1** on both `test_before` and `test_after` (strict 3D-IoU ≥ 0.25 hit rule).
- **Learned:** averaging an object's embeddings over all views blurs it, so scoring by its 3 best views fixed "red cube" ranking below the blue box. Merging masks on "overlap / smaller mask" let one floor mask chain the red cube to the blue box; IoU (overlap / union) can't chain like that. Windows' 260-char path limit bites uv, PIL and tsc: `SPACEDIFF_DATA` keeps scans on a short path.
- **Next:** record a real room, check `semantic/debug/*_proj.jpg`, then Week 3: align two snapshots and diff objects.

## 2026-12-19 — Week 3: git diff for rooms

- **Did:** `scramble_scan.py` (fair test: random scale/rotation/shift applied to splats + cameras), `align.py` (~670 starting rotations scored by same-colour overlap, then colour-aware trimmed ICP with scale), `diff_scans.py` (Hungarian matching + "is it really gone?" checks against the splats and cameras), `eval_diff.py`, and a viewer diff mode with a before/after slider, arrows and a change list. Synthetic room: alignment error < 0.001° / 0.001 % over 5 scrambles; changes precision 1.00, recall 1.00 in both directions; 0 false changes against a scrambled copy of itself.
- **Learned:** plain ICP can't fix even a 10° error on a flat floor, because nothing in a plane "feels" an in-plane rotation. Pairing points by xyz + colour pulls back ~20°, which set the sweep step to 15°. FPFH+RANSAC failed on the uniform synthetic floor, but a brute-force sweep scored by colour overlap never did. Whole-object SigLIP embeddings barely separate different small objects (0.83–0.95), so the splats' own median colour became the second matching gate. SAM cuts the floor into ~30 tiles per scan; the geometry check (old spot empty? new spot empty before?) rejected the 2 that looked like changes.
- **Next:** a real before/after rescan of my room, metres instead of units (`metres_per_unit`), and colour checks that survive different lighting.

## 2026-12-19 — Week 4: lighting and metres

- **Did:** `relight_scan.py` (new exposure / white balance / gamma on splats and photos, then re-index), `colour_match.py` (per-channel `a = gain · b^gamma`, fitted on matching percentiles before alignment and on the overlap after), the curve stored in `align.json` and applied before every colour test, `eval_diff.py --relight`, `calibrate.py` (metres from an object's edge, two points, or copied through an alignment), and a "lighting fixed" note in the viewer.
- **Numbers:** before the fix, 3 of 4 relit rescans misaligned by 28–100° and a 40 % darker rescan gave 38 fake changes. After: 10/10 align to < 0.01°, colours within 0.01–0.03 of the truth, and the dim rescan gives exactly the 3 real changes. Calibration recovers 0.5369 m/unit on the scrambled rescan (truth 0.5369).
- **Learned:** my first two colour fixes were worse than nothing. Free-form histogram matching copies noise in the colour proportions; regressing A colour on B colour over nearest-neighbour pairs fitted gamma 0.5 instead of 1.0 (regression dilution). A two-number curve on percentiles can't overfit and doesn't care who is paired with whom. Also: thin both clouds to the same voxel size before comparing their colour spreads.
- **Next:** a real before/after rescan with lamp light in the evening; tune `--radius` / `--empty` on real phone noise.

## 2026-12-19 — History and questions

- **Did:** `history.py` chains many snapshots into the first one's frame and follows every object as a track (from each diff's matched pairs, now saved in `diff.json`); `ask.py` answers *when / where / how far / still there / what changed* questions locally; `eval_history.py` builds questions from the ground truth; `/api/history`, `/api/ask`, and a timeline + Ask box in the viewer.
- **Numbers:** 4-snapshot synthetic history (changed, relit, restored): 13/13 questions right; the relight-only step gives 0 changes; the room vs a scrambled, 40 % brighter copy of itself gives 0 changes.
- **Learned:** a track needs gaps. The green ball leaves and comes back, and without rejoining (same label, embedding similarity 0.994, similar size) it would be two objects with half a story each.
- **Next:** see the timeline in the browser on a real multi-day scan of my room.

## 2026-12-20 — Partial rescans, faster indexing, tests and reports

- **Did:** CPU unit tests and GitHub Actions CI; `demo.py` (whole synthetic demo in one command); `report.py` (shareable HTML change report with before/after photos); SAM in FP16; `render_test_views.py --target --arc --keep-seen` to film just one corner; gravity-based alignment for partial rescans; a coverage-aware ground truth; an *uncertain alignment* warning in the CLI, viewer and report.
- **Numbers:** FP16 SAM gives the same masks (IoU >= 0.995) and halves segmentation (143 s -> 71 s). A corner scan in a random frame aligns into the full room to < 0.003° both ways, with 0 false changes; the 15 objects outside it are "not scanned". Every full-room pair still scores 1.00 / 1.00; history 13/13.
- **Learned:** averaging the cameras' "down" axes only works for a full circle; on one side of a room it leaned 42° off vertical. Phones keep their picture's x axis level, so up is perpendicular to all the right-vectors. The phone's height above the floor is a free scale prior. And some failures are the data's fault: when everything in the shared corner changed, a checkerboard floor fits two poses equally well, so the right output is a warning, not a guess. Also: indexing on battery ran ~5x slower (GPU at 210 MHz).
- **Next:** a real partial rescan of one corner of my room.

## 2026-12-21 — Reconstruction noise and a scan health check

- **Did:** `noise_scan.py` (jitter, floaters, holes, colour noise on a copy of a scan), `eval_noise.py` (14 noise levels, changed and unchanged pairs), `check_scan.py` (registration, level phone, phone height, floaters, blur, indexed, calibrated, each with advice), and four fixes the sweep found: merge a change split into fragments, keep the fragment with the most splats, treat floor/wall labels as structure, and drop lone splats before alignment.
- **Numbers:** before the fixes, 2 cm jitter gave precision 0.67, 40 % holes and "bad phone" 0.75, and 10-20 % floaters flagged the alignment as uncertain. After: all 14 levels at precision 1.00 / recall 1.00, 0 false changes on the unchanged room, alignment within 0.41° even at 4 cm jitter; the floater levels also run about 2x faster.
- **Learned:** voxel thinning is unfair to floaters. A surface with 1000 splats in a voxel keeps one point, and so does a lone floater, so 10 % floaters became about a third of what alignment saw. Also: a box-size rule for "this is the floor" breaks once holes cut the floor into small patches; the label is a better signal.
- **Next:** run `check_scan.py` on a real phone scan and compare its floater and blur numbers with the synthetic levels.

## 2026-12-21 — One command, and many rooms

- **Did:** `compare.py` (two videos or snapshots to a checked diff and report, resumable, stops on a failed health check), a second synthetic room (`test_study`: plank floor, purple box, orange ball, the same red cube), `locate.py` (which known room is a new scan?), `eval_locate.py`, and `compare.py friday.mp4` with a single input, which finds the room and diffs against that room's latest earlier snapshot.
- **Numbers:** object-embedding similarity is 0.934–1.000 within a room and 0.867–0.894 across rooms; locate gets 13/13 (9 right rooms, 4 new rooms); the study's own diff scores 1.00 / 1.00 on the first try.
- **Learned:** the alignment is too forgiving to recognise rooms on its own. The lighting fix maps one room's grey checkerboard onto the other's brown planks, and a corner scan of the first room "fits" the study at 0.93. Being robust to lighting and being able to tell rooms apart pull against each other, so the room check leans on what the objects *are* and uses the layout only as a veto.
- **Next:** a real before/after scan of my room after 6 pm, then check the locate thresholds with two real rooms.

## 2026-12-21 — Filming from the phone

- **Did:** a capture page (`viewer/capture.html`) for phones: tips, a Film button that opens the phone's camera, upload with progress, live job progress, and the result with links to the report and the 3D diff. On the server: `POST /api/upload` (streams the video to disk), `POST /api/jobs`, `GET /api/jobs/{id}`, and `jobs.py`, which runs `compare.py` one job at a time and reads its progress lines. The viewer opens a diff from the URL (`?scan=&compare=`).
- **Tested:** in the browser pane at phone size: a fake video uploads, fails at frame extraction and says so ("Stopped while trying to build snapshot ...: Invalid data found when processing input"); the same name can be retried; a real job on two snapshots shows the 3 changes in metres, and "See it in 3D" opens the right diff. 74 tests.
- **Learned:** three small things the screenshots caught: `display: block` on a button beats the `hidden` attribute; an error message written for the command line ("run the same command again") is useless on a phone; and a failed ffmpeg leaves an empty `input/` folder that looked like "frames done" to the resume logic. Also, `<input type="file" capture>` instead of the camera API: it works on plain http, which a phone on home Wi-Fi needs.
- **Next:** film the room from the phone after 6 pm, through this page.

## 2026-12-21 — Catching a bad video in seconds

- **Did:** `check_video.py` (length, resolution, light, blur relative to the video's own frames, speed by phase correlation between frames sampled 4 times a second, and a camera that never moves), run first by `compare.py` for every new video; `GET /api/tools` and a warning on the capture page when COLMAP or Brush is missing; capture page screenshots in the README; the whole demo re-run as a regression check.
- **Numbers:** 7 generated videos (a good pan, plus too fast, dark, blurred, short, still, low resolution): each bad one fails only its own check, the good one passes, in about 2 s each. The demo: search 3/3, every diff 1.00 / 1.00, history 13/13, rooms 13/13.
- **Learned:** the demo re-run "failed" rooms at 8/13, but the room finder was right every time: my own `compare.py` test runs had tagged the scans with room names, and the scorer read that runtime tag as its answer key. Ground truth now comes from the scene variant, which nothing writes to. Also, `find_tool()` only knows the tools in its table, and asking it for ffprobe raised a KeyError that my code reported as "not a video": catch the errors you expect, not the ones you happen to hit.
- **Next:** install COLMAP and Brush, then the real scan after 6 pm.

## 2026-12-21 — The real tools, end to end

- **Did:** installed COLMAP 4.2.1 (CUDA) and Brush 0.3.0 (checksums matched the published ones); checked `scan.py`'s Brush flags against 0.3.0; ran two generated 30 s videos of the test room through everything: video check, frames, COLMAP, Brush, indexing, health checks, alignment, diff, report.
- **Numbers:** COLMAP placed 60/60 cameras in 60 s; Brush took 7 min for 7,000 steps; the whole two-video run took 20.8 min. The diff found exactly the 3 true changes. The move: 0.50 m at first, 0.86 m after the calibration fix (truth 0.89 m).
- **Learned:** a trained splat is not a point cloud on surfaces. About 28 % of its splats are haze (big, nearly see-through blobs that make the photos look right), and object edges are smeared. Haze seen through a mask became a "red cube" larger than the room; the smeared edges made the 0.5 m box measure 0.93 m. Both were invisible on synthetic scans, where every splat sits exactly on a surface. Also: adding "cyan cube" to the label list made the blue box a "cyan cube". A new label has to be checked against every object it could take over (now "white ball", which takes none of 148).
- **Next:** the real phone scan.

## 2026-12-21 — The phone page with the real tools

- **Did:** a Quick / Best detail choice on the capture page (7,000 steps at 1280 px, or Brush's default 30,000); the health check's floater warning moved to 12 % after real scans; the viewer starts at one of the scan's real cameras; the whole phone flow run through the browser with a video.
- **Numbers:** upload to result in 10.3 min with Quick; the same 3 changes, the move at 0.84 m (truth 0.89 m). Real Brush scans measure 8 to 10 % lone splats and diff exactly, so a 5 % warning fired on every good scan.
- **Learned:** a trained splat is meant to be seen from inside. From outside it is a dark shell (where the black background of the photos was) with the room hidden inside, so "frame the bounding box" showed nothing; starting where a camera stood fixes that for real rooms too. Separately, the viewer sometimes drew nothing after loading until the view was dragged: Spark re-sorts splats only when the view moves, so the render loop now asks again whenever a scan is shown with no splats active. And a browser tab in the background draws 1 to 2 frames a second, which made a working page look broken in screenshots.
- **Next:** the real phone scan.

## 2026-12-21 — Phone video formats

- **Did:** made the test video into the formats phones actually record (portrait stored sideways with a rotation flag, 4K portrait, HEVC in a `.mov`, HDR as HLG and as PQ) and ran each through frame extraction, the video check and, for HLG, the whole pipeline.
- **Numbers:** HDR frames read as is kept only 60 % (HLG) and 36 % (PQ) of the colour saturation; after Mobius tone mapping, 96 %. The HLG video then built and diffed with every label and all 3 changes right, in 10 minutes. A 4K portrait video now gives 960 x 1280 frames instead of 1280 x 2276.
- **Learned:** ffmpeg turns rotated video upright by itself, but `ffprobe` reports the stored (sideways) size, so anything that sizes frames from the probe has to apply the rotation too. For HDR, picking a tone-mapping curve on a test video with no highlights favours "clip", which would blow out every lamp and window in a real room; Mobius is nearly as exact below the knee and keeps them. Also fixed: `compare.py`'s summary took the scale only from the "before" snapshot, so a new uncalibrated scan of a calibrated room printed units while the diff itself said metres.
- **Next:** the real phone scan.

## 2026-12-22 — Room finding on trained scans, one command to start

- **Did:** ran room finding and word search on the scans made from video for the first time; rewrote room finding around photo matching (`photos.py`); fixed room tags; `start.py` with a QR code for the phone; the viewer says when a search has no clear match.
- **Numbers:** old rule on trained scans: the same room after changes fitted at 0.79-0.80 (cutoff 0.80, so "a new room"), a different room at 0.81. Photo points: different rooms at most 25, full scans of the same room 62 or more (19-43 between the dimmed synthetic scan and trained ones). Synthetic cases still 13/13. Word search: 9 of 9 objects on top at 48-97 %, absent things never above 2.5 %.
- **Learned:** a better copy of the answer in the library hid the failure: the trained "after" scan was found only because the same video had been built twice. Test with the library a user would have. Whole-photo embeddings did not separate the rooms at all. Matching points one way only is not enough either: many points can match a single point, and RANSAC calls that agreement (a different room passed 50 until matches had to be mutual). My first check missed it because it tried each pair in one direction.
- **Next:** the real phone scan.

## 2026-12-22 — Builds that survive sleep, restarts and a change of mind

- **Did:** kept the computer awake during builds; saved jobs to disk so they continue after a restart; Stop and Continue on the phone page; a disk space check before an upload; each build stage now marks itself finished only at the very end.
- **Numbers:** this laptop is set to sleep after 3 idle minutes, and the shortest build takes 10. Stopping during COLMAP took 0.1 s and left nothing running. With the server stopped during training, the job continued by itself at the training step. That build, cancelled twice and restarted once, still found its room and all 3 changes.
- **Learned:** resuming is only as good as the test for "finished". A stopped frame extraction left a few frames, and the next run took them for all of them and would have built the room from the first seconds of the video. Stopping a program does not stop what it started either: Brush would have kept the GPU. On Windows a job object ends the whole tree, even if the server is killed.
- **Next:** the real phone scan.

## 2026-12-22 — A lost video, and a new look

- **Did:** found the likely reason why a 15 s video filmed on the phone never arrived, and fixed it; redesigned the phone page and the 3D viewer; rooms stand upright in the viewer, with boxes that fit the objects; search no longer uses the graphics card.
- **Numbers:** a 300 MB upload through the built page takes 1.3 s on the computer itself. The blue box's outline went from 1.25 to 1.02 units high once it stood upright. Search on the processor: 0.2 s. A build had failed with a graphics card error while a search ran; continued with searches every 3 s beside it, now on the processor, it finished with all 3 changes right.
- **Learned:** the phone was served by the development server, whose page reloads itself when it gets its connection back, which happens when a phone switches to the camera app and returns. The reload throws the video away without a word. People get the built page now. Also: a page that can lose someone's work has to say so, and a video too short to use should be refused on the phone, not after the upload.
- **Next:** the real phone scan.

## 2026-12-22 — Lost Wi-Fi, timelines and a floor plan

- **Did:** videos are sent in 8 MB pieces and continue after a lost connection; every room gets its timeline without a command; snapshots can be renamed and deleted in the viewer; search says where something was last seen, in this room or another; the photo report has the new design.
- **Numbers:** a 60 MB upload, cut off at 26 % for some seconds, went on by itself and arrived byte for byte the same. The timeline of five snapshots took 10 s to build the first time. Searching all 14 snapshots takes 0.2-0.4 s once their objects are loaded. 124 tests.
- **Learned:** the report's map had been a mirror image since it was written. Every number in it was right, so nothing failed; it only showed next to the 3D view once the map was good enough to recognise the room. A picture needs a test of its own: this one checks that north is to the left of east. Also: trained scans have few, large splats (about 13,000 here), so a map of dots is nearly empty, and each splat has to be drawn with its own shape.
- **Next:** the real phone scan.

## 2026-12-22 — A shaky 15-second video

- **Did:** short videos give more pictures, and only the sharp ones; COLMAP gets a second try; a room folded onto itself is noticed; the video check no longer refuses hand shake, and a refused video can be built anyway; 144 object names instead of 45; small things are kept.
- **Numbers:** a simulated 15 s lap with hand shake: 2 of 30 cameras before, 51 of 60 now, and all 3 changes found in 9.7 minutes. every loose piece of floor or wall scored at most 0.044 on "looks like a thing, not like the room", the real objects at least 0.061.
- **Learned:** three times the obvious number was the wrong one. More cameras placed was worse: 56 of 60 with nearly half of them metres off, against 53 that were right to 2 cm. More object names were worse: "paper" alone renamed 140 of 224 objects, because bare wall looks like paper. And my first test video gave 59 of 60 cameras while showing nothing, because it was a photo sliding sideways and not a walk; only comparing with the true camera positions showed it.
- **Next:** the real phone scan. All of this is still measured on made-up rooms.

## 2026-12-22 — A lived-in room

- **Did:** a test bedroom with 18 things, twins and small objects on furniture, and nine changes; pairing settles what stayed in place first; smaller things are kept; the viewer says a room is loading until it can be seen; `start.py` tells when a newer version exists and gets it with `--update`.
- **Numbers:** 6 of 9 changes found at first, 8 after the pairing fix, 9 with the smaller size limit, and no false change in any of the three. The rooms built from video files, and the old synthetic pair, still give exactly their three changes, and word search is still 3 of 3. 165 tests.
- **Learned:** three objects on an empty floor hid a real fault. With several plain white things in the room, a pillow that was gone was paired with a shoe that never moved, and the shoe with a new bowl. The 3D check rightly refused both moves, and the two real changes went with them without a word. A check that refuses something has to ask what it was instead.
- **Next:** the real phone scan. This room is still made up: plain shapes in even light.

## 2026-12-22 — The lived-in room, filmed

- **Did:** built the furnished test room from shaky video, start to finish; pieces that hold two things no longer join them; sizes are compared in a way that turning does not change; small things are judged by the photos that can show them; a wrong name can be corrected, and the new one follows the object through the snapshots; search results no longer vanish when there are many snapshots.
- **Numbers:** both films: 58 of 60 cameras placed, everything within about 10 cm of its true place, 12.4 minutes for the pair. Changes found: 5 of 9 with 2 false at first, now 6 of 9 plus the mug as *added* instead of *moved*. Ideal pictures of the room: still 9 of 9. 179 tests.
- **Learned:** perfect pictures had said 9 of 9, the film said 5. One cut-out with a stool and its rug in it was enough to hide the stool's move and invent two changes. Twice as many photos took twice as long and found less. A box around a thing is a poor measure of its size: for the same carton it differed by a factor of 1.9, the distance of its splats from the middle by 1.1.
- **Next:** the real phone scan. Then the book and the vase.

## 2026-12-22 — A second look

- **Did:** things too small to be sure of are kept, hidden, and the comparison decides: they count when they are clearly gone or new and no other change explains that. Timelines follow them as well.
- **Numbers:** the filmed lived-in room: 8 of 9 changes, was 6 (the book and the vase). The mug is still *added* instead of *moved*. No new false change in 18 comparisons of the test rooms, though some of those scans hold 7 doubtful pieces of floor. 191 tests.
- **Learned:** one scan cannot tell a small vase from a bit of wall, but two scans can: only the vase goes away. The first rule for "another change explains this" was simply being near one, and it hid the book, because the new bowl stands right beside its place. Asking what covers the spot now is the better question.
- **Next:** the real phone scan.

## 2026-12-22 — Filmed like a phone does it

- **Did:** a video that lies on its side, because the phone was flat when recording started, is noticed and turned upright; a tip about small things on the filming page; the health check no longer counts doubtful things as walls.
- **Numbers:** a new film of the furnished room (portrait against landscape, automatic brightness and colour, HEVC, uneven frame times): 57 of 60 cameras placed, 8 of 9 changes, no false one; no changes against a film of the same state; its room found among 19 other snapshots, with 267 matching points; scans of the other rooms have 12 at most. The same film lying on its side: also 8 of 9 and no false one. The rule: 20 of 20 standing scans left alone; laid on their side, 18 turned right and 2 left alone (scans of one corner, too little turning to tell). 200 tests.
- **Learned:** the picture axis that turns least is the vertical one. Without the fix *up* was 90 degrees wrong, and nothing would have said so. The rules made for the earlier film held on one they had never seen.
- **Next:** the real phone scan.

## 2026-12-22 — A room it had never seen

- **Did:** one clear photo of a small thing is enough to keep it for the comparison (the mug); a second furnished room to test on; the other film's photos can take a change back; size and colour count when pairing; the first download of a model shows its progress; running out of memory is said in plain words. The steps for a new user were followed in a fresh copy, two uploads included.
- **Numbers:** the first furnished room: 9 of 9 and no false change, in three films. The new one: 5 of 9 with 6 false at first, 7 of 9 with 1 false now. All 17 film pairs of the other rooms and the ten older pairs came out as before. 220 tests.
- **Learned:** 9 of 9 on a room the rules were made with says little: the next room gave 5. Splats are poor evidence on plain surfaces, and the photos were there all along. The fresh copy found two things no test had: ten silent minutes of downloading, and an error about a paging file.
- **Not known:** both films of a test room follow nearly the same path, within 3 degrees. How often the photo check can help when two real films differ more has not been measured.
- **Next:** the real phone scan.

## 2026-12-23 — The first real room

- **Did:** two handheld films of a real, crowded room. COLMAP is told the phone's lens; a quick turn no longer counts as a leap in the path; things are recognised in the other film's photos from another side; places the other film saw only from elsewhere are not judged.
- **Numbers:** first film: 72 of 73 pictures placed correctly, was 49 and all of them wrong. First report that worked: 38 entries, about 14 of them real. Now 25, with 15 real, 6 false and 4 that can't be told. The made-up rooms give the same results as before.
- **Learned:** the test films had a lens close to COLMAP's guess, so they could never show this fault. The two scans line up within 0.4 % of the room; the false entries came from judging by splats. Of two equal pillows one was gone and the other one nearly hid it: only the older test room showed that.
- **Not known:** how it does on a second real room. The rules were made on this one, and checked by one pair of eyes.
- **Next:** another real pair, in 1080p with slower turns; then the changes still missed and the wrong names.

## 2026-12-23 — Maybe

- **Did:** a change the films don't show well enough is a maybe, with the reason, in a list of its own: in the app, on the phone page, in the report, in the timeline and in the answers. The arrow of a moved thing no longer grows with the distance.
- **Numbers:** two builds of the real room, 51 entries checked by eye. Certain: 27, with 22 real, 2 false and 3 that can't be told. Maybe: 24, with 8 real, 10 false and 6 that can't be told. The made-up rooms find the same changes as before; in their 17 film pairs 4 of 69 became maybes, all 4 real. 245 tests.
- **Learned:** the confidence number hardly told real from false. How well the two films show the spot did. Three comparisons at once were too many for 15 GB of memory next to a running app: 7 of 17 failed and had to be run again.
- **Not known:** whether these limits hold in a second real room.
- **Next:** that second room.

## 2026-12-23 — Names, memory, and a fix that was not one

- **Did:** a thing is named by the untouched photo as well as its cut-out. A comparison needs less than half the memory, and the search model makes room when a build starts. The phone page says when the computer builds on battery.
- **Numbers:** 71 of 88 names right in the two scans of the real room, was 60. A comparison: 2.3 GB down to 1.0, with the same result number for number. The 25 pairs of test rooms find the same changes as before. 252 tests.
- **Tried and dropped:** folded clothes on a table are missed because SAM never cuts them out. With looser limits (0.80 and 0.92 instead of 0.88 and 0.95) it does, and 14 certain changes became 24. By eye that is 13 real and 6 false, where it was 11 and 1, and the clothes were still not among them.
- **Learned:** on battery the graphics card ran at 292 of 2100 MHz: 20 photos took 7 minutes instead of 1. More cut-outs means more pieces of the same thing, which do not match between two scans.
- **Not known:** whether the new names do as well in a second real room. The words were chosen while looking at this one.
- **Next:** that second room.

## 2026-12-25 — Is it right?

- **Did:** in the 3D view each change can be marked right or wrong, and what was missed can be written down. `answers.py` prints the score of every comparison somebody checked. A wrong change leaves the count, the 3D view and the report; a maybe that is right becomes certain.
- **Why:** the made-up rooms come with their truth and the real one does not. It was judged by eye with scripts that were thrown away, by someone who was not in the room.
- **How:** an answer is kept with the kind and the place of the change, because comparing again numbers the objects anew. A change once marked right and no longer reported counts as missed, so the answers also test the next version of the program.
- **Not known:** any score yet. Nobody who knows the real room has marked it.
- **Next:** a second real room, filmed with a list of what was changed.

## 2026-12-25 — The second real room

- **Did:** the first films of a second real room, in 1080p. The app found none of the four changes that can be seen in them. Four causes, four fixes: a camera path with one hurried step no longer loses to a shorter one; a thing that only two photos show is compared too; things are looked for in 40 photos instead of 20; a printed pattern that comes into view is only a maybe. A photo of a bare wall no longer stops a build.
- **Numbers:** second room: 67 of 72 photos placed, was 40. Certain: 4, with 3 real and 1 false. Maybe: 8, with 1 real. All four changes are there. First room, with the same settings: certain 16, with 13 real, 2 false and 1 that can't be told; it was 15, with 11, 2 and 2.
- **Learned:** the first guess was a bad line-up of the two scans. Matching the details of the photos in 3D showed it was right to 0.2 degrees, and sent the search elsewhere. The same measurement proved that the camera path thrown away was the right one: both halves of it fit the other scan.
- **The price:** with the two-photo rule a bag that was half hidden is now reported as gone. And 40 photos do worse than 20 in two made-up rooms: 13 of 18 true changes fully right, was 16. A cup was paired with a new bottle, and a stool was merged with the rug it was moved to. Kept, because both real rooms gain.
- **Then:** a pair already found is looked at again when one of the unsure things fits better. The cup is itself again and the bottle is new: 15 of 18. The 25 test pairs and both real rooms stay as they were. The stool on the rug is still wrong.
- **Not known:** how it does on a room it was not repaired on. Both real rooms have now been used for that.
- **Next:** a third room, scored without changing anything.

## 2026-12-25 — What a pillow had covered

- **Did:** a piece that comes into view where something was taken away, and that looks just like a piece beside it, is only a maybe. The same the other way round, for what a new thing covers. In answers.json two changes that overlap keep their own answers: one used to wipe out the other's.
- **Numbers:** second room: 3 certain, all real, was 3 of 4. The false one was a patch of the bed sheet under the pillow (likeness 0.98 to the patch beside it). The remote control that lies in the same place stays certain: nothing is that much like it (0.88). First room, two made-up rooms and the 25 test pairs: nothing changed.
- **Not known:** whether it helps elsewhere. It was made for the one case it solves.
- **Next:** the stool that is merged with the rug it stands on.

## 2026-12-25 — A stool is no rug

- **Did:** two groups of cut-outs that photo after photo shows side by side stay two things, whatever links them, and the strongest links go first. What stayed in its place is settled best fit first.
- **Numbers:** a stool on a rug, both cut out separately in more than 20 photos, had become one object through a few doubtful links. Now they are two. With 40 photos the two made-up rooms are at 16 of 18, was 15: as many as with 20. Both real rooms: the same changes as before.
- **Learned:** the 25 test pairs found a second mistake. With the stool and the rug apart, one pair lost a stool that had moved: the rug was taken for the stool and the stool for the rug, because the lowest sum prefers two poor pairs to one good one.
- **Left as it is:** the two changes that are still missed are one mistake. A cushion that went and a parcel that came are as big and look alike (0.97), so one is said to have become the other. Both places are in the report.
- **Next:** a room it has not seen.

## 2026-12-25 — From start to end once more

- **Did:** the whole way again as a visitor and as a user: a fresh clone, the quick start, a build from two films that was stopped and continued, both real rooms in the app, every link of the README.
- **Found:** opened a few seconds before the API answers, the viewer said "No rooms yet" and stayed that way. No answer is not an empty list: it now says that SpaceDiff is starting, and asks again.
- **Found:** 9 of the 16 things listed as new or moved in a real room could not be found with words: search skipped what indexing was unsure of, a comparison does not. Search now looks at those too, and still skips floors and walls. Over 22 words in six snapshots no clear hit got worse, and a word for something that is not there still scores near zero.
- **Learned:** on battery the search for objects took 528 seconds for one room, against 135 to 190 on mains power. The capture page already says so when a build runs on battery.

## 2026-12-25 — The kettle that could not be found

- **Did:** "kettle" in a real room gave the desk, although a comparison listed a kettle. The kettle is seen in three photos and scored 0.0056, the desk 0.0061. Its name was right, because names are chosen with the photo around the thing as well, and search does not look at that. A guessed name now counts too: after every clear match, before everything else, marked "maybe". "shoes" finds a "shoe".
- **Numbers:** every name SpaceDiff knows, searched in six snapshots. All 101 clear first hits stayed, and so did the answers for things that are not there. 27 weak first hits changed. Of the 25 in real rooms about 10 are right by eye, so "maybe" is what they are. 278 tests.
- **Found:** the box was at the right place, but nobody could tell: the view flew there from a side that was never filmed, where a splat is only blur. It now comes from where the camera stood in the photo that shows the thing biggest, and stops a little closer.
- **Learned:** a guess is worth showing as long as it does not stand before something better and does not claim to be sure.

## 2026-12-25 — Seeing a change happen

- **Did:** what search does since the kettle, comparisons and answers do now: the view goes to where the thing was filmed from. All 29 changes of a real room have such a place. Then it fades from before to after once, because a removed mug was an empty box until somebody moved the slider.
- **Did:** of a thing that moved far, the view showed both places, from so far away that neither could be seen. It now shows the place in the snapshot the slider is on.
- **Found:** a question about something that is not there was answered about the closest thing, with no word of doubt: "where is the bicycle?" gave the backpack. It now says first that nothing clearly matches. 281 tests.
- **Learned:** a result that is right but cannot be seen is not finished.

## 2026-12-25 — One change at a time

- **Did:** a new comparison animation for the README, drawn by build_art.py the way the viewer shows a clicked change: go there, fade from before to after. `--gif diff` draws only that one, in 17 seconds.
- **Found while drawing it:** with every box equally bright nobody can tell which one is meant. Three boxes are bearable, the 16 of a real room are not. The viewer now dims the others until *Reset view*.
- **Found on a phone's screen:** the timeline was cut off at the right and hid the very thing an answer pointed at. It fits now, and the view puts what it looks at in the middle of the part that can be seen.
- **Learned:** drawing a picture of the program is a test of the program.

## 2026-12-25 — What people say counts everywhere

- **Did:** a timeline and the questions about it now follow the answers people give in a comparison. The bedroom's timeline listed the 4 real changes and 8 that somebody had called wrong; now it lists the 4. A thing that was "removed" and was not is "probably still there".
- **Did:** a maybe is told as a maybe: "may have moved", not "moved".
- **Found:** a thing with two names got one of them by chance: a water bottle that moved was a "hairbrush" in the timeline. It is now called what the comparison calls it. 284 tests.
- **Did:** MIT license. Ultralytics, which runs SAM 2.1, is under the AGPL-3.0; the README says so.

## 2026-12-26 — SAM 2.1 without Ultralytics

- **Did:** `cut_out.py` runs SAM 2.1 through transformers and asks it about a grid of points, as Meta's mask generator does. Ultralytics (AGPL-3.0) is gone, with three packages that came with it. Peak GPU memory 1.7 GB instead of 2.2 GB, same speed.
- **Found:** how the photo is made square matters. Stretched, a fifth of the old masks were not found again, and in a real room two things that were still there were "removed". Filled up with grey, all masks of the compared photos were found again.
- **Measured:** six pairs of snapshots, indexed with both versions. 76 of 77 listed changes are the same. One real change is lost (a pillow, a maybe before) and two false ones are new (both in one real room).
- **Found:** all three hung on a threshold: for the pillow, 3 matching details became 5 because the edge of a mask moved a little, and 5 mean "still there". A next step could be to ignore details at the very edge of a mask.

<!-- Template:
## YYYY-MM-DD — Day N: <title>

- **Did:**
- **Learned:**
- **Next:**
-->
