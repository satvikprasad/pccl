**How this reproduction works**

**Rebuilding the synthesizer**

PCCL takes a network and a collective (a data exchange among a group of NPUs, i.e.
accelerators such as GPUs) and produces a schedule: which link each chunk of data
crosses, and when.

**Inputs**

- **Topology.** NPUs joined by links. Each link is one-way, so a bidirectional connection
  is two links.
- **Collective.** A list of chunks, each with one source NPU and a set of destination NPUs.
  Any collective reduces to such a list. In an All-to-All among NPUs 0, 1 and 2, NPU 0 has
  one chunk for NPU 1 and another for NPU 2, and so on. Several groups running at once
  simply contribute more chunks to the list.

**Timesteps and link reservation**

Time is divided into timesteps, each long enough to send one chunk over one link. Every
link has one slot per timestep, and each slot carries at most one chunk. A reserved slot
is never reused, so no two chunks ever contend for a link.

**Routing one chunk**

1. At timestep 0, only the source NPU holds the chunk.
2. At each timestep, every NPU holding the chunk forwards it over each outgoing link whose
   slot is free, to every neighbour that does not have it yet. NPUs are visited in order of
   their ID, so if two NPUs could reach the same neighbour, the lower ID forwards it.
3. An NPU that receives the chunk during timestep *t* can forward it from timestep *t + 1*.
   An NPU whose links are all reserved waits and retries at the next timestep.
4. Stop once every destination holds the chunk.
5. Keep only the hops that lie on a path to a destination, and reserve those slots.
   Relay NPUs on those paths stay in the schedule, even if they are outside the group.

**Routing all chunks**

For each chunk, compute the hop count from its source to its farthest destination.
Route chunks in decreasing hop count, keeping list order between equal counts. Long
routes get the idle network, and short routes fill the remaining capacity.

**Example (the paper's Fig. 6)**

Five NPUs are joined by the links 1→2, 1→3, 2→3, 2→4, 3→4, 3→5, 4→5 and 5→1. A chunk has
source NPU 2 and destinations 1 and 3.

| Timestep | Hops | NPUs holding the chunk afterwards |
|---|---|---|
| 0 | 2→3, 2→4 | 2, 3, 4 |
| 1 | 3→5 (4→5 is skipped, NPU 3 is visited first) | 2, 3, 4, 5 |
| 2 | 5→1 | all destinations reached |

The hop 2→4 leads to no destination, so it is dropped. The schedule reserves 2→3 at
timestep 0, 3→5 at timestep 1 and 5→1 at timestep 2. NPU 5 is not a destination but stays
as a relay.

**Reductions**

Collectives that sum chunks (Reduce-Scatter, All-Reduce) are scheduled the same way, then
run backwards in time with every link reversed. A broadcast tree, reversed, becomes a
reduction tree.

Where the paper is vague, its own worked examples decide. The code reproduces those
examples exactly (Figs. 6, 7 and 15).

**Measuring it**

A schedule is only a list of hops, so it is timed in **ASTRA-sim**, a network simulator
that models each link's bandwidth and latency.

PCCL is compared against **Direct**, where every NPU sends each chunk straight to its
destination over a fixed route. This is how current collective libraries implement
All-to-All.

Both run on the same simulated network, through the same code path, and are timed
the same way. Results are reported as a speedup: Direct's time ÷ PCCL's time.

Two small fixes to ASTRA-sim (in `patches/`) make this possible. One lets it model any
topology, and the other makes it issue sends in the order the schedule gives. Each fix
is checked against latencies computed by hand.

**Settings the paper leaves out**

Where the paper gives no value, the following are used:

- Every link: 100 GB/s bandwidth, 500 ns latency.
- 128 MiB of data per NPU.
- One chunk per source-destination pair.
- Process groups are whole rows of the mesh, placed as in the paper's Fig. 17.

Some results depend heavily on these settings, especially on the chunk size. Each
result is therefore shown next to the paper's numbers, along with how much it changes,
rather than tuned until it matches.

**Results so far**

Blue bars are this reproduction, and orange bars are read off the paper's figures. A bar
at 1.0 means PCCL is no faster than Direct.

**Fig. 19: more process groups sharing an 8×8 mesh.** With one chunk per pair, the
results match the paper from two groups upward but fall short with a single group.

![Fig. 19, one chunk per pair](docs/figures/fig19_chunks1.png)

Splitting each pair's data into four chunks closes the single-group gap but overshoots
with two or three groups.

![Fig. 19, four chunks per pair](docs/figures/fig19_chunks4.png)

**Fig. 16: larger meshes with more process groups.** PCCL is faster at every size, but
by less than the paper reports: 1.83× on average with one chunk per pair and 2.23× with
four, against the paper's 2.68×.

![Fig. 16, one chunk per pair](docs/figures/fig16_chunks1.png)

![Fig. 16, four chunks per pair](docs/figures/fig16_chunks4.png)

No single setting matches both figures. Fig. 16's 8×8 point and Fig. 19's three-group
point describe the same experiment, yet the paper reports different values for them
(2.59× and 1.85×).
