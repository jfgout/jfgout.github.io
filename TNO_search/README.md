# tnotrack: recovery manager for the DECam TNO candidates

`tnotrack` is a single Python file for coordinating the recovery of the 127 candidates published in the Hugging Face dataset [huangzs/decam-tno-candidates](https://huggingface.co/datasets/huangzs/decam-tno-candidates) across several observatories.

It does the following:

- **Downloads** each candidate's astrometry (`bodies/<id>/positions.psv`) and the team's orbit files.
- **Fits its own orbits.** The model integrates the Sun, Jupiter, Saturn, Uranus and Neptune, with light-time and the observer's position on Earth. Outlier rejection is automatic, and a covariance gives the 1σ uncertainty ellipses. Your network's astrometry is added to the fit as soon as you import it.
- **Computes ephemerides for any MPC observatory code:** RA/Dec, V, rate and position angle, altitude, and the uncertainty ellipse. They also give the Sun's altitude, the solar elongation, the Moon's altitude (topocentric), its distance from the candidate and its illuminated fraction.
- **Plans a night** at one or more sites. Candidates are ranked by hours above your minimum altitude in darkness, magnitude margin against each station's limit, short arc, recovery status, needing a second night, Moon, galactic crowding, and whether the 3σ region fits in the field.
- **Keeps a recovery log** of who tried, detected, measured or reported which object, on which night and from which station. You can log the **MPC 80-column tracklets you send to the MPC** directly.
- **Coordinates the network:** flag **priority targets** and **assign targets to stations**. Collaborators can merge each other's logs, flags and assignments.
- **Searches the MPC's files** (`mpcsearch`) for each candidate: is it already a known, designated object, and does the **Isolated Tracklet File** hold unlinked observations of it from other stations? Matches are flagged everywhere.
- **Graphical interface** (`gui`): pick a station and a night, then see the candidates ranked and colour-coded by recovery status, along with overall progress. Click a candidate for its altitude chart, tonight's ephemeris and its log, and to record an observation. You can also edit stations and paste astrometry there.
- **Writes a static HTML report:** a read-only copy of the interface in one file that works offline, so you can email it to your partners or post it.

## Install

You need Python 3.9 or newer, plus `numpy` and `scipy`:

```
pip install numpy scipy pyerfa
```

`pyerfa` is optional but recommended. With it, Earth and planet positions are accurate to the kilometre level. Without it, a built-in low-precision theory is used, which gives systematic errors of roughly 0.1–0.3″ at 40 au. That's fine for planning, but not ideal for fitting your own sub-arcsecond astrometry. Run `python tnotrack.py selftest` to check your installation.

## First run

```
python tnotrack.py sync                    # download the dataset into ./tnotrack_data
python tnotrack.py obscodes                # MPC observatory list (exact station coordinates)
python tnotrack.py fit --all               # fit all orbits (well under a minute)
python tnotrack.py compare                 # sanity check vs. the predictions in the team's orbit files
python tnotrack.py station add W05 --lim-mag 22.5 --fov 25 --min-alt 25 --sigma 0.4
python tnotrack.py station add <CODE> --lim-mag 23.5 --fov 12 --min-alt 30   # your 1 m partner, etc.
```

A station that isn't in the MPC list can be given coordinates directly: `--lat 31.68 --lon -110.88 --alt 2300` (east longitude; negative means west).

## When the ALE team updates its list

The ALE dataset changes as their scan of the DECam archive continues: candidates are added, dropped or renamed, and orbits and positions are refreshed. To bring your copy up to date (your own observations, logs and assignments are never touched):

```
python tnotrack.py sync --refresh          # read the dataset again (first time after an update: --refresh checks every candidate)
python tnotrack.py fit --changed           # refit the new and changed candidates
python tnotrack.py mpcsearch <IDs it lists>  # search the MPC and the ITF for them (or: mpcsearch --resume)
python tnotrack.py external match          # match them with the other teams' lists (or import a newer merged list)
python tnotrack.py report --out ...        # regenerate the static report, if you publish one
```

- **`sync`:** reads candidates.csv fresh every time and lists what changed: new candidates, changed ones (orbit, positions or status), and those no longer in the dataset.
  - **Downloads:** without `--refresh`, a candidate's positions are downloaded again only when its line in candidates.csv changed; `--refresh` downloads them all.
  - **Revised positions** replace the old ones.
- **Dropped candidates** stay in your database with your observations, marked *dropped*.
- **Renamed candidates:** if a dropped candidate has the same orbit as a new one, `sync` says it was probably renamed. Your observations stay under the old ID.
- **Flags:** the GUI shows **new**, **updated** and **dropped** (**dropped → C…** for a probable rename) in the Flags column until the next update. Hover for the date.
- **Re-run sync** whenever you like: a sync that finds nothing new keeps the last list of changes.

## Every night

```
python tnotrack.py plan --site W05                      # tonight, ranked
python tnotrack.py plan --site W05,<CODE> --date 2027-01-12 --html plan.html --export-obs obs_tonight
python tnotrack.py ephem C504 --site W05 --start 2027-01-12T02:00 --days 1 --step 30m
python tnotrack.py obs C504 --format mpc               # all astrometry of a candidate (or --format psv)
```

## Recovery status

| Status | Meaning |
|---|---|
| open | no activity yet |
| planned | a station has logged a plan |
| attempted | searched for but not seen (`attempted` / `not_found`) |
| detected | seen (`detected` / `measured`), but nothing reported to the MPC yet |
| reported | reported to the MPC on **one** night |
| recovered | reported to the MPC on **two or more** nights |

A night counts as reported if any station logged `reported` for it, or if network astrometry from that night is accepted by the orbit fit. That astrometry must either belong to a `reported` log entry or have no log entry at all, since imported astrometry is taken as submitted. A night that is only `detected` or `measured` doesn't count: an object reported on one night and only detected on another stays *reported*. Two stations on the same night count as one night. Positions that the fit rejects don't count.

## Logging MPC tracklets

Paste or pass the report exactly as you sent it to the MPC. Header lines (COD, OBS, MEA, TEL…) are fine:

```
python tnotrack.py tracklet sent_to_mpc.txt --dry-run   # preview: identification and offset from prediction
python tnotrack.py tracklet sent_to_mpc.txt             # store it
```

For each tracklet (one object, one station, one night), the program does the following:

1. **Identifies the candidate.** It uses the designation in columns 6–12 (e.g. `C504`, or the MPC designation set with `cand set`). If that doesn't match, it compares the position with every candidate's prediction and accepts the nearest one within max(60″, 5σ). `--cand` forces a candidate.
2. **Reports the offset** from the predicted position, in arcseconds and in σ. It warns when the offset is suspicious, or when no candidate is near.
3. **Stores the astrometry,** using your station's σ for the weights.
4. **Writes a `reported` log entry** for that candidate, night and station. The entry keeps the tracklet text, and the observer comes from the OBS line or `--observer`. Logging the same night again updates that entry instead of duplicating it.
5. **Refits the orbit.** It warns if the fit rejects the new positions, which usually means a misidentification.

In the interface: **Log tracklet…**, then paste, *Preview*, and *Log tracklet(s)*.

### Checking what the MPC did with your tracklets (WAMO)

The program asks the MPC's *Where Are My Observations?* service (its WAMO API) about every tracklet in your log. It sends the 80-column lines you logged, exactly as you submitted them, plus each tracklet's trkSub and station code. The answers are matched back to the candidate, so you don't need to recognise a tracklet ID.

```
python tnotrack.py wamo                       # check all logged tracklets not yet published
python tnotrack.py wamo C504 --all            # one candidate, including published ones
python tnotrack.py wamo --show                # show the stored results without asking the MPC
python tnotrack.py wamo --set-designations    # record the designation the MPC uses for each candidate
```

Each tracklet gets a state and a summary:

| State | Meaning |
|---|---|
| published | published, with the designation and the reference (MPEC/MPS) |
| identified | identified, publication pending |
| processing | in a processing queue (e.g. tno/new), or on the NEOCP |
| itf | placed in the Isolated Tracklet File |
| problem | rejected, deleted, near-duplicate, not a minor planet… |
| not_found | not found at the MPC (yet) |

In the interface, the **MPC status** tab lists the tracklets by candidate, with a **Check with WAMO** button. **▸** shows the MPC's message for every observation, **⧉** copies the lines for the [WAMO web page](https://minorplanetcenter.net/wamo/), and **record** stores the MPC designation. The candidate panel shows the WAMO state under each tracklet. The static report shows the results of the last check.

A check takes one request per 400 identifiers, spaced to stay within the MPC's limit of 5 requests per second. Recently submitted tracklets can take a while to appear.

### Correcting a tracklet or a report

Each log entry remembers the positions its tracklet added. In the candidate panel, click **edit** on an entry. You can change any field or the tracklet text, or choose another candidate if it was misidentified.

- **Preview** shows the corrected tracklet's offset from the prediction, and what would change.
- **Save** replaces the old positions with the new ones and refits the orbit (or both orbits, after a move).
- **Delete entry…** (or ✕ in the log) removes the entry and its positions.

The same from the command line:

```
python tnotrack.py log list --cand C504                         # find the entry id
python tnotrack.py log show 4ef0                                # the entry, its tracklet, its positions
python tnotrack.py log edit 4ef0 --tracklet corrected.txt --dry-run
python tnotrack.py log edit 4ef0 --tracklet corrected.txt       # replace the tracklet and its positions
python tnotrack.py log edit 4ef0 --cand C275                    # wrong object: move entry and positions
python tnotrack.py log edit 4ef0 --notes "seeing 3\"" --mag 22.1
python tnotrack.py log rm 4ef0                                  # delete entry and positions (--keep-obs keeps them)
```

Edits and deletions travel with `log export` / `log import`. A partner's copy updates the entry and its positions, a deleted entry disappears there too, and the affected orbits are refitted.

## Is a candidate already at the MPC? (MPC search)

```
python tnotrack.py mpcsearch                  # first run downloads Distant.txt and the ITF, then searches everything
python tnotrack.py mpcsearch --show           # stored results only (add --all for every candidate, --details for the MPC lines)
python tnotrack.py mpcsearch C504 --details   # one candidate, with every match
python tnotrack.py mpcsearch --download       # fetch fresh copies of both files first
python tnotrack.py mpcsearch --known-only     # or --itf-only
python tnotrack.py mpcsearch --resume         # continue an interrupted search (Ctrl-C keeps what is done)
python tnotrack.py mpcsearch --max-sigma 2    # search the ITF only where the prediction is good to 2' (1σ)
python tnotrack.py mpcsearch C030 --purge     # delete stored results (of these candidates, or all without IDs)
python tnotrack.py mpcsearch --purge-files    # ... and the downloaded files and ITF index too
```

The search has two parts.

**Known objects.** The candidate's own positions (dataset and network) are compared with every orbit in the MPC's [Distant.txt](https://www.minorplanetcenter.net/iau/MPCORB/Distant.txt) (TNOs, Centaurs, scattered-disk objects, updated daily). A fast two-body pass keeps the known objects within 1.5° of the candidate at the start, middle and end of its arc, plus any with a very similar orbit. Each is then propagated with the same N-body model as the fits, with light time and the observer's position, to every one of the candidate's observation times. The result is one of:

| Result | Meaning |
|---|---|
| identified | a near-perfect fit: rms ≤ 10″ (`--id-tol`), and ≤ 3″ for an orbit with U = 0 |
| linked | the known object's MPC orbit is poor, but **one orbit fits both the candidate's positions and the object's published observations**: candidate residuals ≤ 1″ rms, MPC observations ≤ 2″, almost none rejected. On top of that, the joint orbit must agree with the candidate's own orbit within 5σ, cover at least four nights, and be bound with q > 5 au |
| no fit | shortlisted, but no orbit fits both sets of observations: a different object |
| unchecked | shortlisted, but the MPC observations could not be fetched (network): not flagged |
| near | nearby in the sky, positions don't fit: a different object (shown for information) |

Only *identified* and *linked* flag a candidate (**= designation**).

How a known object gets shortlisted for the joint fit: its orbit must be poor enough to explain the offset at the candidate's dates, and the candidate's positions must follow its motion. The offset limit is twice the drift per decade given by its U value (U=2: 39″, U=4: 13′, U=6: 2°, capped at 2°), scaled by the time between the candidate's positions and the years the object was observed (*Gap yr*, at least 0.3 yr). The shape test requires the rms left after removing a constant offset and a linear drift to be at most 20″ or 1% of the offset. For each shortlisted object (at most two per candidate), the program downloads the object's observations from the MPC's get-obs service, keeps them for a week in `tnotrack_data/mpc/obs/`, and fits one orbit through both sets of observations. `--no-link` skips this, leaving such objects *unchecked*.

The orbit-similarity value D (Southworth–Hawkins, with the perihelion term made relative, Δq/q) is shown for information only. `--distant MPCORB.DAT.gz` uses the full MPC orbit file instead (objects with q > 5 au).

**Isolated Tracklet File (ITF).** The [ITF](https://www.minorplanetcenter.net/iau/ITF/itf.txt.gz) holds the tracklets the MPC could not link to any object, mostly from the large surveys. It's a big download (a few hundred MB, millions of lines). The program reads it once and keeps an index of the slow movers: tracklets moving at most 10″/h (`--max-rate`), plus single positions. For each candidate with a fitted orbit it then:

1. Finds the years in which the prediction is usable: the 1σ uncertainty must be at most 5′ (`--max-sigma`, in arcmin; also a field in the tab). A short-arc candidate is therefore searched only near its own arc. A candidate that is too uncertain everywhere is skipped and marked *too uncertain*.
2. Predicts the geocentric position and its uncertainty ellipse (from the fit's covariance) at the time of every indexed tracklet in those years.
3. Keeps the tracklets inside the 4σ ellipse, with a 2″ floor for ITF astrometry, that move at the predicted rate and direction, within the tracklet's own precision.
4. Refits the orbit with each of the best three (`--verify`) added. A real match fits: tracklet residuals of a few arcseconds at most, with the orbit's rms almost unchanged. A chance alignment is rejected by the fit. A fit only counts as a confirmation (**fits**) where the prediction was better than 1′. Where it was more uncertain, any nearby tracklet can be fitted, so the match stays a lead (**ITF ?**), with a note.

Each candidate has a time limit (90 s, `--timeout`), and each refit has 20 s. The candidates are searched in a separate worker process. If a candidate doesn't finish in time, or gets stuck anywhere, even inside a numerical library, the worker is stopped and replaced. The candidate is then marked *timed out*, the search moves on, and a line is printed in the terminal where the program runs. Starting the worker takes a few seconds. Set the environment variable `TNOTRACK_INPROCESS=1` to search without it. ITF lines dated before 1950 or after next year are ignored.

Each tracklet found is one of:

| Kind | Meaning |
|---|---|
| match, **fits** | another station's tracklet that fits the orbit: the candidate was observed and reported before, unlinked |
| match, no fit / unconfirmed | inside the ellipse and moving right, but the refit rejects it (or wasn't tried) |
| yours | from one of your stations: the configured stations, the stations in your log and in your imported astrometry (add others with `--own W99,X12`) |
| team | at the same times as the dataset's own positions: the discovery team's submission |

**Discovery credit.** Under the MPC's rules ([MPEC 2010-U20](https://rankinstudio.com/Asteroid_Discovery_Credit_MPEC_2010-U20)), the discovery opposition is the earliest one with observations on at least two nights. Credit goes to whoever submitted the first observations at that opposition, and a single-night ITF tracklet counts once the opposition has a second night. The program groups each candidate's ITF tracklets (other stations, yours and the team's) by opposition and counts their nights, i.e. groups more than 12 h apart:

| Credit | Meaning |
|---|---|
| ok | at most one night at every earlier opposition |
| likely taken | an opposition before yours has two nights of confirmed ITF tracklets (refit, or the team's own positions): it would be the discovery opposition, and the note names the first observer there |
| at risk | two nights at an earlier opposition, but not all confirmed; or another station's ITF tracklet at **your** opposition, observed before your first night |
| yours | the earliest two-night opposition comes from your own stations |

"Your opposition" is the one of your network's first observation of the candidate, or of today if you haven't observed it yet. Submission times aren't public, so the observation dates stand in for them. Candidates that are *likely taken* or *at risk* get a **credit ✗** or **credit ?** badge, and ▸ in the MPC search tab shows the tracklets and nights for each opposition. Up to six ITF matches per candidate are now confirmed by a refit (`--verify`), so that both nights of an opposition can be checked.

The magnitude difference from the prediction (ΔV, with rough band corrections) is shown as a warning only. The *Searchable* column gives the years in which the prediction is good enough to search, with the 4σ ellipse inside 3°. A short-arc candidate can't be searched far from its arc.

**Flags.** A candidate that is the same object as a known one (*identified* or *linked*) gets a red **= designation** badge. Tracklets from other stations that fit add **ITF ✓n**, and unconfirmed ones **ITF ?n**. Yours and the team's don't flag a candidate. The badges appear in the station table, the most-promising table, the candidate panel and the static report. `cand list` has an *MPC search* column, and `plan` adds an "MPC …" note. **hide already reported** (station tab) hides the identified candidates, those with fitting ITF tracklets, and those reported by another team.

In the interface, the **MPC search** tab has a **Search the MPC** button. Leave the box next to it empty to search all candidates, or type one or more IDs (`C033, C504`). The table then shows just those candidates, with or without matches, and the candidates just searched are outlined. **Clear results…** deletes the stored results of the candidates in the box, or of all of them. When clearing everything, it also offers to delete the downloaded files. The search runs in the background with a progress bar and a **Cancel** button, so you can keep working. Cancelling keeps the results of the candidates already done, and **skip candidates already searched** continues from there. **↻** on a row, or **Search the MPC for …** in the candidate panel, searches that one candidate again. The tab shows the files in use, your stations, and a row per candidate with matches. **▸** opens every known object and ITF tracklet found, with its offset, significance, rate, refit result and the MPC lines. Designations link to the MPC database page. Expect well under a minute for the known-object search. The first ITF search spends most of its time downloading and indexing the file, and later searches reuse the index.

## Skydex findings as candidates to track

[Skydex](https://skydex.org) is where many searchers post their finds (DECam, Rubin, Euclid, Roman, MPC ITF links...). Most TNO findings there come with a full orbit (with mean anomaly and epoch) and their astrometry, so unlike the other lists they can be planned and observed. To bring them in:

```
python tnotrack.py skydex              # or: Other lists tab › Update from Skydex
```

- **What is read:** the program reads the Skydex repository on GitHub (github.com/macrogrants/skydex). The first run downloads about 800 small files; later runs only the files that changed. `--source <folder>` reads a local clone instead.
- **Which findings are kept:**
  - findings of moving objects whose kind is outer Solar System (TNO, KBO, centaur, scattered, detached…) or whose orbit has a ≥ 25 au;
  - precoveries of known objects, null results and audits are skipped;
  - withdrawn findings are skipped unless you add `--withdrawn`.
- **What each object brings:**
  - the finding's orbit (front matter `viewer_data.el`, or the batch's orbit file);
  - every position in its ADES, MPC 80-column or astrometry CSV files, including follow-ups;
  - for batches, positions are matched to objects by tracklet ID or file name.
- **Orbits:**
  - *Fitted* from the posted positions when they span at least ~300 days on 2+ nights.
  - Otherwise the *finding's own orbit* is used (flagged: uncertainty unknown), because it usually rests on more data than was posted.
  - Objects with neither are skipped: a one-night tracklet cannot be pointed at.
  - **H** is taken from the finding, or estimated from the posted magnitudes.
- **They become ordinary candidates:** they are planned, ranked, logged and searched like ALE candidates (`mpcsearch`, `external match`), under their own names (e.g. DP2-U001, XMM40D, MC-KBO01).
  - **Skydex flag:** hover it for the finding, its author, its MPC note and the date.
  - **Notes column:** links to the finding.
  - **Name clash:** a name already used by an ALE candidate becomes SKY-<name>.
- **Their positions are not yours:** they never count as your team's reported nights. If you log or import your own positions of a Skydex object, those count as yours, even when the finding already reposted them (as your DP2-U001 follow-up was).
- **The other teams' status:** objects that are also in the merged list (OrbitSift, Skydex posts…) get the MPC status flags from it (credit ✗, race…).
- **Run it again** to pick up new findings and updates. An object no longer on Skydex is kept, flagged *Skydex (gone)*.

## Other searches (OrbitSift, TESS, Giorgi, Barbaste, Skydex, the ALE team)

### The merged list (recommended)

`TNO candidates master.csv` merges six lists into one row per object: ALE/OpenRSI, the OrbitSift catalog (407 objects), TESS (Han et al.), Giorgi (NSC north), Barbaste (2026-11-15) and the Skydex posts, with who says they submitted each object. Import it like any other list:

```
python tnotrack.py external import "TNO candidates master.csv"
```

It replaces the separate OrbitSift, TESS, Giorgi, Barbaste, Skydex and ALE-flag imports. Import a newer version again to update it.

- **Cross-identifications:** when the merged list says an object is one of your ALE candidates (C180 = OrbitSift GCT0349 = TESS TNO-1), the program uses that link directly instead of an orbit-shape guess. Its looser pairs ("Possible links") become *possible links*, treated like a probable match. The objects it doesn't link to an ALE candidate are still matched by orbit shape.
- **MPC status of each object:**
  - *designated*;
  - *reported* (someone says they reported or submitted it);
  - *likely reported* (Giorgi's "likely", or the ALE flag "others' unlinked MPC tracklets exist");
  - *race* (OrbitSift "not yet submitted", or a Skydex post prepared but not submitted);
  - *published only* (e.g. TESS alone);
  - *open* (no known report from anyone).
- **On your candidates:** the Flags column shows *credit ✗* (reported or designated), *maybe claimed* (likely reported, or a possible link to a reported object), *race* / *race?*, *race won* (you already have two reported nights), *listed*, or **open** (in the merged list with no known report). The ALE flags *ALE reported*, *ALE likely* and *ALE doubtful* (not seen where expected, or held back) appear as their own badges. The Notes column gives who submitted, e.g. *Barbaste PBFE14: submitted, in review (Barbaste 2026-11-15)*. The station-plan filter **Other lists** has an *open (no known report)* option.
- **Other lists tab:** all the objects in the merged list, including those that are not ALE candidates. For each: its MPC status, its IDs in each list, your matching candidate (click it to open it), who submitted it, designation, H, a, e, i and notes. You can filter by status, show only objects that are not your candidates, search, and export to CSV. The tab is also in the static report.
- **Station plan:** with **other lists' objects** ticked (the default), the objects of the merged list that are not ALE candidates follow your candidates, under a separator.
  - They show their MPC status flag (hover it for who submitted it, the designation and their IDs), an *other list* status, H, and their IDs in the Notes column. The observing columns are empty.
  - Click one to open it in the Other lists tab.
  - The text filter, the Other lists filter and **hide already reported** apply to them too.
- **hide already reported** (station plan, also the most-promising list) hides every candidate already reported to the MPC by someone:
  - designated, or identified with a known object;
  - reported or submitted by another team (credit ✗), likely reported, or a possible link to such an object (maybe claimed);
  - or with other stations' tracklets in the Isolated Tracklet File that fit its orbit.

  Races and open candidates stay.
- **Only ALE candidates can be planned.** The other lists give orbit shapes (a, e, i, node, perihelion) but no epoch or mean anomaly, so there are no positions to observe. An ALE ID in the merged list that is not in your candidate list is shown greyed: sync the dataset to get it.
- Statuses are as the authors state them on the list's date, and change daily.

### Separate lists

Other teams publish candidates that may be yours, usually with only a, e, i and a magnitude, and with their positions withheld. Import their lists, and every candidate is matched by orbit shape:

```
python tnotrack.py external import OrbitSift_registry.csv     # id, st (SUB/NOT/DES), a, e, q, i, V
python tnotrack.py external import TESS_Han2026.csv           # id, status, a, e, i, H, V  (in the external/ folder)
python tnotrack.py external import ALE_DECam_candidates.csv   # id, ev: the ALE team's own flags (MPC = reported)
python tnotrack.py external list            # matches worth attention (--all: also weak and rejected ones)
python tnotrack.py external confirm C180 TESS "TESS TNO-1"    # the same object
python tnotrack.py external reject C254 OrbitSift GCT0040     # not the same object
python tnotrack.py external undo C254 OrbitSift GCT0040
python tnotrack.py external clear TESS
```

Any CSV with the columns `id, status, a, e, i` (plus optionally `q, H, V, desig, note`) works. The list's name is guessed from the IDs (GCT means OrbitSift); otherwise use `--source NAME`. A file with `id, ev` columns is read as the ALE team's flags. Importing a list again replaces it.

**Statuses** and what they mean for credit (credit goes to the first report the MPC receives):

| Status | From | Credit |
|---|---|---|
| designated | OrbitSift DES, or `desig` given | likely taken |
| reported | ALE flag *MPC* (already reported to the MPC; the flag doesn't say by whom; the ALE team invites others to report) | likely taken |
| submitted | OrbitSift SUB ("candidate": archival astrometry submitted, held for review) | likely taken, if accepted |
| queued | OrbitSift NOT ("not yet submitted": second batch) | at risk: report first |
| published | TESS paper, not submitted | none |

**Matching.** The candidate's a, e and i (the dataset's elements) must agree with theirs within:
- a: 0.6% of a (at least 0.2 au);
- e: 0.004;
- i: 0.05°.

To each limit the program adds half a unit of the list's last digit, since OrbitSift gives i to 1° and e to 0.01, and three times the uncertainty of our own fitted orbit, which is large for short arcs. The magnitude must also agree: their V minus our H between 14.3 and 18 (widened for orbits that come closer than 30 au or go beyond 60, from 5 log(q(q−1)) − 0.6 to 5 log(Q(Q+1)) + 0.6), or |ΔH| ≤ 1.2 when they give H. With OrbitSift's rounding, these limits are the ones of the original cross-match: 0.55° in i, about 0.008 in e, and max(0.25 au, 0.6%) in a.

The *chance* column repeats the test with their orbit shifted by ±3–6° in i or ±3–4% in a, and gives the average number of our candidates that would match **as closely as this one**. The window is shrunk to how close the match actually is (down to a quarter of it; the rounding of their values is always allowed in full), so a near-exact agreement scores better than one at the edge of the limits. Strength follows from it:
- **strong:** chance ≤ 0.1, no other candidate as close to their object, and no other object of theirs matching this candidate;
- **probable:** chance ≤ 0.5;
- **weak:** anything else. Weak matches are listed but don't flag a candidate.
- Without a fitted orbit, an arc under one year moves one step down (strong to probable, probable to weak).
- With a fitted orbit, each match is scored twice: with our orbit's uncertainty, and on the elements alone (when they match without it). The better score is kept, so a short arc's large uncertainty does not hide a near-exact agreement. A match that passes only thanks to our uncertainty, and is ambiguous (other candidates as close, or other objects of theirs matching too), is weak.
- **Corroboration:** when objects from two different lists agree with each other and both match the same candidate, and one of them picks that candidate unambiguously, the match is marked *agrees with …* and becomes strong (if it is at least probable on its own). Example: C180 = OrbitSift GCT0349 = TESS TNO-1.

The matches are recomputed automatically the first time the program opens a database matched with an older rule.

The *mult.* column counts the candidates matching their object and their objects matching this candidate (for example C254 matches both GCT0004 and GCT0040).

Matches are probabilistic. They are most reliable at high inclination or eccentricity, and weakest among cold classicals (i of about 2–5°, e of about 0.05). Use **same** / **not the same** (or `confirm` / `reject`) to record what you know, for example that C164 is 2026 XB1.

**Where it shows:**
- **Flags column**, right after the ID in the station plan, the most-promising list and the MPC status tab (and next to the ID in the candidate panel and the Observations tab). It holds every flag: the known-object match (*= 2019 YB1*), the Isolated Tracklet File (*ITF ✓1*, *ITF ?2*, *credit ✗ / ?*), a team's own flag (*ALE reported*) and one status flag from the other lists. Hover any flag for its details; click the column header to sort by it (claimed first). The other-lists status flag (hover it for the matches) is one of:
  - **credit ✗** (red): claimed: designated, reported to the MPC or submitted by another team, with a strong match or their own flag;
  - **maybe claimed** (rose): the same, but the match is only probable;
  - **race** (amber): another team plans to submit it (OrbitSift "not yet submitted"); **race?** if the match is only probable. Make sure a second night at this opposition is reported to the MPC, by anyone, before they submit;
  - **race won** (green): a race where you already have two reported nights, so this opposition has the earlier second night;
  - **listed** (blue): in a list, nothing submitted (e.g. TESS only): credit not affected.
  - **list?** (grey): only a weak resemblance to an object in another list (probably a different object). Resemblances that fit only because our own orbit is very uncertain are left out.
  - A team's own flag also gets its badge (**ALE reported**). The **credit ✗ / ?** badge from the Isolated Tracklet File search is kept when it says more than the other lists do.
- **Notes column** (station plan and most promising), and the line under each candidate in the Observations and MPC status tabs: the details, for example *OrbitSift GCT0349: not yet submitted · agrees with TESS TNO-1*, *(probable match)*, or *resembles … (weak)*. At most three, then *+N more*.
- **Candidate panel:** an *Other lists* box, whether or not the MPC search has been run. It gives the verdict for discovery credit (claimed, race or not affected), then every match: their object with a link to the list, its status, their a / e / i, Δa, Δe, Δi, magnitude, chance and multiplicity. Weak and rejected matches are included, with **same** / **not the same** buttons. If no list has been imported yet, the box says so.
- **Other lists filter** (station plan toolbar, also applies to the most-promising list): any · in another list · claimed or maybe claimed · race · race won · in no other list · hide claimed. The line under the toolbar counts how many of the candidates shown are in other lists.
- **Text filters** (station plan and Observations tab) also search the other lists: type *GCT0264*, *TESS* or *OrbitSift*.
- **Observations CSV** has an *other_lists* column.
- **Discovery credit:** the column and the **credit ✗ / ?** badge take other teams' reports into account. **hide already reported** hides candidates already reported by anyone (see the merged list above).
- **MPC search tab:**
  - an *Other searches* column, with each match (Δa, Δe, Δi, magnitude, chance, multiplicity) under ▸;
  - **import a list…**, **re-match** (after new orbit fits), and the list of their objects that match none of yours;
  - `cand list` shows the same flags.

## Priority targets and station assignments

```
python tnotrack.py priority add C504 C275        # flag (rm to unflag; list)
python tnotrack.py assign add C504 --site W05    # assign (rm to unassign; list; several codes: --site W05,G40)
python tnotrack.py plan --site W05 --mine        # only targets assigned to W05 (--priority-only also exists)
python tnotrack.py cand list --priority          # or --site W05
```

These change the planner score:

| Condition | Score change |
|---|---|
| Priority target | +20 |
| Assigned to the station being planned | +15 |
| Assigned only to other stations | −10, so stations don't duplicate effort |

The weights are in `SCORE`. In the interface, click the ★ in the table to flag a target, and tick stations in the candidate panel to assign it. The ★-only and "assigned to this station" checkboxes filter the list. The progress panel lists the priority targets and each station's assignments. The report has a *Priority targets and assignments* section.

## Recording what happened

```
python tnotrack.py log add C504 --site W05 --observer "A. Observer" --status detected --mag 22.3 --notes "6x300s"
python tnotrack.py log add C092 C275 --site <CODE> --observer "Partner" --status not_found --lim-mag 23.4
python tnotrack.py log list                             # or --cand C504 / --site W05
python tnotrack.py log edit 1b0d --status reported      # first characters of the id are enough
python tnotrack.py import my_measurements.txt --source W05   # ADES PSV/XML or MPC 80-column; refits automatically
python tnotrack.py cand set C504 --designation "2026 XY123"  # once the MPC designates it (then MPC lines with it are matched)
python tnotrack.py cand list --status recovered
```

The log statuses are `planned`, `attempted`, `detected`, `not_found`, `measured`, `reported` and `weather`. Imported astrometry is matched to a candidate through the trkSub or designation field, such as `C504` in columns 6–12 of an MPC line. If the lines don't name a candidate, add `--cand C504`. A network observation counts as a recovery only if the orbit fit accepts it. If a fit rejects a position, look at it with `obs C504`. Use `exclude <oid>` to drop a bad position for good.

## Graphical interface

```
python tnotrack.py gui
```

This opens the interface in your web browser; it runs locally, and nothing is sent anywhere. It has:

- **Six tabs:** *Station plan* (the ranked list for the chosen station and night), *Most promising · all stations*, *Sky map*, *Observations*, *MPC status* (what the MPC did with your tracklets, via WAMO) and *MPC search* (known objects and the Isolated Tracklet File).
- **Observations tab:** every observation and attempt of the network, grouped by candidate and sorted by night. Each entry is marked by outcome:
  - **reported** to the MPC, with its WAMO status when checked;
  - **observed, not submitted**: detected or measured, or imported astrometry without a log entry;
  - **failed**: attempted, not found, or weather;
  - planned entries are hidden unless you tick *planned*.

  Each group header gives the counts, the date range, the stations and the number of nights with detections. You can filter by outcome, station or text (candidate, observer, notes), order the candidates by ID, by most recent or by first observation, collapse groups, and see each tracklet's MPC lines. **edit** opens the entry, and **CSV** downloads the rows shown. The static report has the same tab, read-only.
- **Header:** the station picker, the night (‹ › to step through nights, *Tonight*), and optional overrides for the limiting magnitude and minimum altitude.
- **Ranking choice:**
  - *Planner score:* adds recovery urgency (short arc, not yet recovered, needs a second night, recently observed) and penalties (Moon, crowded field, large uncertainty).
  - *Magnitude + time:* only how far the candidate is below the station's limit, and how many hours it is observable over the next 30 nights.
- **Sliders:**
  - *V ≤* shows only candidates at least this bright. It stops at 25, so fainter objects are always hidden.
  - *Hours ≥* shows only candidates observable at least this long, counting either tonight or the next 30 nights (choose in the menu next to it).
  - *σ ≤* shows only candidates whose 1σ position uncertainty (error-ellipse semi-major axis) is at most the chosen value. This slider is logarithmic, from fractions of an arcsecond to arcminutes.

  The sliders filter the station table, the most-promising table and the sky map, and *reset* clears them. They also work in the static report.
- **Candidate table:** each row is tinted with the status colour (open, planned, attempted, detected, reported, recovered). Use the status chips to filter, the checkbox to include objects that are too faint or not observable, and the column headers to sort.
- **Progress panel:** status counts, log entries by station, and recent activity.
- **Candidate panel** (click a row): altitude through the night, on a background that runs from white (day) through grey (civil, nautical and astronomical twilight, labelled C/N/A) to black (dark night). At night the background turns lighter grey where the Moon brightens the sky at the target, using the Krisciunas & Schaefer (1991) moonlit-sky model, and the legend gives the worst brightening, in mag/arcsec², while the target is observable. The panel also has an **interactive 3D orbit view** (Sun, planets, Kuiper belt, the candidate's orbit and position). Drag to rotate or tilt, scroll or pinch to zoom, shift-drag to pan; there are Top, Edge-on and Oblique presets and a fullscreen button. Below the view, a date slider (one orbital period, centred on the selected night), a calendar and a ▶ play button move the candidate and the planets in time; *night* returns to the selected night. These are two-body positions, so far from the present they are indicative only. an hourly ephemeris with uncertainties (each row has an **Aladin** link to check for bright stars nearby: it opens a page with Aladin Lite on the DSS2 colour survey, centred exactly on the predicted position, with a fine red cross at the prediction (gap ±2″, to locate it to 1–2″ when zoomed in), larger finder ticks further out, and a circle for the 3σ region. The field is 1.5× the station's field of view, or the ±3σ region if larger. The page header also has a plain Aladin Lite link), the recovery log, network astrometry and download links. It also has a form to log an observation; your observer name is remembered.
- **Stations…:** add or edit stations (limit V, field of view, minimum altitude, σ, time zone, and coordinates if needed). **Import astrometry…:** paste measurements; the affected orbits are refitted.

`python tnotrack.py gui --host 0.0.0.0` makes it reachable by others on your local network, at `http://<your computer's address>:8765`. `serve` is the same thing without opening a browser.

## Sharing progress

- `python tnotrack.py report --out progress.html` writes **the same interface as a single read-only file**. It has the same tabs, station picker, filters, sorting, colours, progress panel and candidate panel (altitude chart, ephemeris, log, tracklets, astrometry download), with ephemerides for the next 10 nights. Everything is embedded, so it works offline and can be emailed or posted. Only the editing controls are missing: logging, tracklets, import, stations, ★ and assignments.
  - It opens on *Most promising · all stations*. That tab ranks candidates by magnitude margin (station limit − V, capped at 1.5 mag) and observable hours over the next 30 nights (capped at 3 h/night), each counting for half; `--window` changes the number of nights.
  - It opens with the sliders at **V ≤ 22.7, Hours ≥ 1.5 (tonight) and σ ≤ 10′**, every time it is opened; *reset* returns to these values. Change them with `--v-max 23`, `--min-hours 1`, `--max-sigma 5'` (or `300`, in arcsec), or use `any` to start unfiltered. The interface's **Report** button uses the same defaults.
  - **Ephemerides for the next 10 nights.** The report embeds each candidate's daily position, brightness and uncertainty, about 1 KB per candidate (≈0.5 MB for the full dataset, whatever the number of stations). The page computes everything else itself: the view from each station, altitudes, the Sun and Moon, twilight, moonlight, the elevation chart and the hourly ephemeris with its Aladin links. So the ‹ › arrows and the date picker work for 10 nights. On nights beyond the first, the station table and the most-promising tab are ranked by brightness margin and observable hours, without the planner's score and notes, and the sky map isn't available. The page's values agree with the program's to 0.004″ in position, 0.1° in altitude and 0.01 mag. `--eph-days 14` changes the span, and `--eph-days 0` leaves the ephemerides out.
  - `--date` sets the first night (default tonight). `--nights 3` gives the first three nights the full planner, i.e. scores, notes and sky map. Expect roughly 2 MB for one night with the full dataset, plus about 0.8 MB for each additional full night with two stations.
  - The **Report** button in the interface downloads the snapshot for the night you're viewing.
- `report --classic` gives the earlier long-form page, with all sections on one page and suitable for printing.
- Don't expose the interface to the internet: it has no login.
- Collaborators who run their own copy can swap progress. Run `log export mine.json` and send the file; the receiver runs `log import mine.json`. The file carries the log (with tracklets), the priority flags and the assignments. When the same item was edited on both sides, the newer edit wins.

## Notes

- **Times.** All times are UT. A night is labelled with the evening date at the station, so the UT times of a night often fall on the next calendar day. The station's `--tz` (or its longitude, if `--tz` isn't set) is used only to decide which date "tonight" is.
- **Uncertainties.** They are formal 1σ values, linearised and scaled by the fit's reduced χ². For very short arcs they are approximate, so cover the 3σ region.
- **Scoring.** The planner's weights are in the `SCORE` dictionary near the top of the file.
- **Upgrading.** Databases created by the earlier version are upgraded automatically the first time you run this one.
- **Data location.** Everything lives in `tnotrack_data/tnotrack.db` (SQLite). Back it up, or point `--db` at a shared copy.
