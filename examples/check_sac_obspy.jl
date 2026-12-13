# Check the SAC files of `write_sac` with ObsPy (a local check, not part of the tests: it needs Python with ObsPy).
#
#   julia --project examples/check_sac_obspy.jl /path/to/python
#
# ObsPy reads the files without warnings (except the rounding of delta = 0.004 s to µs, which it always reports), its
# delta, start time and SAC headers match, its great-circle backazimuth and distance from the station and event coordinates
# match `baz` and `gcarc`, its rotation NE -> RT of the BHN/BHE files gives the BHR/BHT files, and the big-endian files it
# writes are read back by `read_sac`.
using SeismicWavePC, GeophysicalModelGenerator, Dates, Random

python = isempty(ARGS) ? "python3" : ARGS[1]
dir = mktempdir()
proj = ProjectionPoint(Lon=35.91, Lat=-2.76)
stations = [Station("ST1", 36.2, -2.5, 0.0, proj), Station("ST2", 35.5, -3.1, -0.2, proj)]
nt, dt = 500, 0.004
v = 1e-6 .* randn(Xoshiro(1), nt, 3, length(stations))
r = Seismograms(collect(dt .* (0:nt-1)), v, v, zeros(nt, 6, 2), zeros(nt, 6, 2), stations, (:x, :y, :z),
                (:xx, :yy, :zz, :yz, :xz, :xy), nothing)
w = TeleseismicWave(:p; angle=20.0, box=(-50.0, 50.0, -50.0, 50.0, -40.0), backazimuth=60.0, trise=1.0)
reftime = DateTime(2025, 1, 1, 12, 0, 0, 500)
kw = (; source=w, channels="BH", reftime, headers=(; knetwk="XX", user0=0.05))
write_sac(r, joinpath(dir, "geo"); kw..., proj, gcarc=60.0, rotate=:zrt)     # geographic headers
write_sac(r, joinpath(dir, "rt"); kw..., rotate=:zrt)                        # (no projection: N, E are y, x)
write_sac(r, joinpath(dir, "ne"); kw...)

script = joinpath(dir, "check.py")
write(script, raw"""
import sys, glob, os, warnings
import numpy as np
warnings.simplefilter("error")
warnings.filterwarnings("ignore", message="Sample spacing read from SAC file")
from obspy import read, UTCDateTime
from obspy.geodetics import gps2dist_azimuth, locations2degrees
d = sys.argv[1]
st = read(os.path.join(d, "geo", "*.sac"))
assert len(st) == 6, len(st)
for tr in st:
    s = tr.stats.sac
    assert abs(tr.stats.delta - 0.004) < 1e-9, tr.stats.delta
    assert tr.stats.starttime == UTCDateTime(2025, 1, 1, 12, 0, 0, 500000), tr.stats.starttime
    assert tr.stats.network == "XX" and tr.stats.channel[:2] == "BH" and tr.stats.station in ("ST1", "ST2")
    assert abs(s.user0 - 0.05) < 1e-6 and s.kuser0 == "P" and abs(s.user1 - 20) < 1e-6 and s.gcarc == 60 and s.evdp == 0
    _, _, baz = gps2dist_azimuth(s.evla, s.evlo, s.stla, s.stlo)
    assert abs((baz - s.baz + 180) % 360 - 180) < 0.2, (baz, s.baz)
    arc = locations2degrees(s.evla, s.evlo, s.stla, s.stlo)
    assert abs(arc - s.gcarc) < 0.2, (arc, s.gcarc)
    if tr.stats.channel == "BHR":
        assert abs((s.cmpaz - s.baz - 180 + 180) % 360 - 180) < 1e-3 and s.cmpinc == 90
print("headers, times and geography: ok")
ne, rt = read(os.path.join(d, "ne", "*.sac")), read(os.path.join(d, "rt", "*.sac"))
for sta in ("ST1", "ST2"):
    s = ne.select(station=sta).copy()
    baz = s[0].stats.sac.baz
    s = s.select(channel="BHN") + s.select(channel="BHE")
    s.rotate("NE->RT", back_azimuth=baz)
    for c in ("R", "T"):
        a, b = s.select(component=c)[0].data, rt.select(station=sta, component=c)[0].data
        assert np.max(np.abs(a - b)) <= 1e-6 * np.max(np.abs(b)), (sta, c)
print("rotation NE->RT: ok")
os.makedirs(os.path.join(d, "big"))
for tr in st:
    tr.write(os.path.join(d, "big", tr.id + ".sac"), format="SAC", byteorder=">")
print("big endian files written")
""")
run(`$python -I $script $dir`)
for file in readdir(joinpath(dir, "big"); join=true)
    tb, vb, hb = read_sac(file)
    ref = only(f for f in readdir(joinpath(dir, "geo"); join=true) if endswith(f, ".$(hb.kstnm).$(hb.kcmpnm).sac"))
    t0, v0, h0 = read_sac(ref)
    @assert ntoh(reinterpret(Int32, read(file)[281:284])[1]) == 2025 "not big endian: $file"
    @assert tb ≈ t0 && vb == v0 && hb.baz == h0.baz && hb.stla == h0.stla && hb.user0 == h0.user0 && hb.reftime == h0.reftime file
end
println("big-endian files of ObsPy read back: ok")
