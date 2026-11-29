import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import L from "leaflet";
import "leaflet.markercluster";
import { MapPin } from "@phosphor-icons/react";
import type { Lens, Tender } from "../data";
import { LENSES } from "../data";
import { eur, LENS_META, pct, windowLabel } from "../model";
import { useStore } from "../store";
import FilterRail from "./FilterRail";
import TenderDetail from "./TenderDetail";
import { LensCards, useFiltered } from "./ExploreView";

// Hex values of the deal-type colours (Leaflet icons are plain HTML, outside React's CSS variables)
const LENS_HEX: Record<Lens, string> = { open_renewal: "#0f4481", new_field: "#478b8d", new_buyer: "#d0860b", watch: "#8a919c" };
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);

// One copy of the world: no repeating maps sideways, so overseas territories (Réunion, Guadeloupe, …) stay
// reachable but the view can't wrap. The first view fits mainland Europe.
const WORLD = L.latLngBounds([-85, -180], [85, 180]);
const EUROPE = L.latLngBounds([34, -25], [71.5, 45]);
const LABEL_ZOOM = 11;

export const PRECISION_LABEL: Record<string, string> = {
  address: "street address",
  postcode: "postcode area",
  city: "city centre",
  nuts3: "NUTS 3 region centre",
  nuts2: "NUTS 2 region centre",
  country: "country centre",
};

/** One pin per buyer: all its predicted calls that match the filters. */
interface BuyerPin {
  bi: number;
  name: string;
  lat: number;
  lon: number;
  prec: string;
  calls: Tender[];
}
type BMarker = L.Marker & { pin?: BuyerPin };

function ring(calls: Tender[]) {
  const n: Record<Lens, number> = { open_renewal: 0, new_field: 0, new_buyer: 0, watch: 0 };
  for (const t of calls) n[t.lens[0]]++;
  let acc = 0;
  const stops = LENSES.filter((l) => n[l]).map((l) => {
    const a = (acc / calls.length) * 360;
    acc += n[l];
    return `${LENS_HEX[l]} ${a}deg ${(acc / calls.length) * 360}deg`;
  });
  return { n, bg: `conic-gradient(${stops.join(",")})` };
}

function pinIcon(p: BuyerPin, selected: boolean) {
  const { bg } = ring(p.calls);
  const k = p.calls.length;
  const size = selected ? 30 : k > 1 ? 24 : 16;
  const inner = k > 1 ? `<b>${k}</b>` : "";
  const label = `<span class="tf-pin-label">${esc(p.name)}</span>`;
  return L.divIcon({
    className: "tf-pin-wrap",
    html: `<span class="tf-pin${k > 1 ? " multi" : ""}${selected ? " sel" : ""}" style="width:${size}px;height:${size}px;background:${bg}">${inner}</span>${label}`,
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
    popupAnchor: [0, -size / 2],
  });
}

/** Cluster icon: a ring split by deal type, with the number of calls (not buyers) in the middle. */
function clusterIcon(cluster: L.MarkerCluster) {
  const calls = (cluster.getAllChildMarkers() as BMarker[]).flatMap((m) => m.pin?.calls ?? []);
  const { n, bg } = ring(calls);
  const total = calls.length;
  const size = total < 10 ? 36 : total < 100 ? 44 : total < 1000 ? 52 : 60;
  const label = `${total} calls: ${LENSES.filter((l) => n[l]).map((l) => `${n[l]} ${LENS_META[l].label.toLowerCase()}`).join(", ")}`;
  return L.divIcon({
    className: "tf-cluster-wrap",
    html: `<span class="tf-cluster" style="width:${size}px;height:${size}px;background:${bg}" title="${esc(label)}"><b>${total.toLocaleString("en")}</b></span>`,
    iconSize: [size, size],
  });
}

/** Buyers that share a point (same address or the same region centre) are laid out on a small sunflower spiral. */
function spread(pins: BuyerPin[]) {
  const at = new Map<string, BuyerPin[]>();
  for (const p of pins) {
    const k = `${p.lat.toFixed(4)},${p.lon.toFixed(4)}`;
    at.set(k, [...(at.get(k) ?? []), p]);
  }
  for (const group of at.values()) {
    if (group.length < 2) continue;
    group.sort((a, b) => b.calls.length - a.calls.length);
    const step = group[0].prec === "address" ? 0.00035 : 0.0012; // ~40 m or ~130 m between rings
    group.forEach((p, k) => {
      const r = step * Math.sqrt(k + 0.5);
      const a = k * 2.39996; // golden angle
      p.lat += r * Math.cos(a);
      p.lon += (r * Math.sin(a)) / Math.cos((p.lat * Math.PI) / 180);
    });
  }
}

export default function MapView() {
  const { ds, selected, select } = useStore();
  const { rows, facets, noLens } = useFiltered();
  const box = useRef<HTMLDivElement>(null);
  const map = useRef<L.Map | null>(null);
  const group = useRef<L.MarkerClusterGroup | null>(null);
  const markers = useRef<Map<number, BMarker>>(new Map()); // by buyer index
  const lastSel = useRef<number | null>(null);
  const [stats, setStats] = useState({ buyers: 0, calls: 0, outside: 0, prec: {} as Record<string, number> });

  // map and cluster layer, once
  useEffect(() => {
    if (!box.current || map.current) return;
    const m = L.map(box.current, {
      zoomControl: true,
      maxBounds: WORLD,
      maxBoundsViscosity: 1,
      worldCopyJump: false,
      minZoom: 2,
      maxZoom: 18,
    }).fitBounds(EUROPE);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      noWrap: true,
      bounds: WORLD,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors · regions &copy; EuroGeographics (GISCO)',
    }).addTo(m);
    // zooming out stops when the whole world (one copy, never repeated) fits the box's width
    const fitMin = () => m.setMinZoom(Math.max(1, Math.floor(Math.log2(m.getSize().x / 256))));
    fitMin();
    m.on("resize", fitMin);
    // the box gets its final size after layout: keep Leaflet's idea of it current
    const ro = new ResizeObserver(() => {
      m.invalidateSize({ pan: false });
      fitMin();
    });
    ro.observe(box.current);
    const labels = () => box.current?.classList.toggle("show-labels", m.getZoom() >= LABEL_ZOOM);
    m.on("zoomend", labels);
    labels();
    const g = L.markerClusterGroup({
      chunkedLoading: true,
      showCoverageOnHover: false,
      spiderfyOnMaxZoom: true,
      disableClusteringAtZoom: 13,
      maxClusterRadius: (z) => (z < 6 ? 64 : z < 9 ? 48 : z < 12 ? 34 : 20),
      iconCreateFunction: clusterIcon,
    });
    m.addLayer(g);
    map.current = m;
    group.current = g;
    return () => {
      ro.disconnect();
      m.remove();
      map.current = null;
      group.current = null;
    };
  }, []);

  // one pin per buyer for the filtered calls
  useEffect(() => {
    const g = group.current;
    const m = map.current;
    if (!g || !m) return;
    g.clearLayers();
    markers.current = new Map();
    const byBuyer = new Map<number, BuyerPin>();
    let outside = 0;
    for (const t of rows) {
      if (t.lat == null || t.lon == null) continue;
      if (!EUROPE.contains([t.lat, t.lon])) outside++;
      const p = byBuyer.get(t.bi) ?? { bi: t.bi, name: t.bn, lat: t.lat, lon: t.lon, prec: t.geoP ?? "country", calls: [] };
      p.calls.push(t);
      byBuyer.set(t.bi, p);
    }
    const pins = [...byBuyer.values()];
    spread(pins);
    const prec: Record<string, number> = {};
    const list: BMarker[] = [];
    for (const p of pins) {
      p.calls.sort((a, b) => (b.p12 ?? 0) - (a.p12 ?? 0));
      prec[p.prec] = (prec[p.prec] ?? 0) + 1;
      const mk = L.marker([p.lat, p.lon], {
        icon: pinIcon(p, false),
        title: `${p.name}: ${p.calls.length} predicted call${p.calls.length > 1 ? "s" : ""}`,
        keyboard: true,
      }) as BMarker;
      mk.pin = p;
      mk.bindPopup(() => popup(p, ds.groupLabel, (i) => select(i), map.current), { maxWidth: 360, minWidth: 280 });
      markers.current.set(p.bi, mk);
      list.push(mk);
    }
    g.addLayers(list);
    setStats({ buyers: pins.length, calls: pins.reduce((s, p) => s + p.calls.length, 0), outside, prec });
    if (list.length) {
      // fit mainland Europe when nearly all pins are there; overseas ones are a pan away
      const ll = list.map((x) => x.getLatLng());
      const eu = ll.filter((q) => EUROPE.contains(q));
      const b = L.latLngBounds(eu.length >= ll.length * 0.95 ? eu : ll);
      requestAnimationFrame(() => {
        m.invalidateSize({ pan: false });
        m.fitBounds(b.pad(0.05), { maxZoom: 10, animate: false });
      });
    }
    lastSel.current = null;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rows, ds]);

  // highlight the buyer of the open call
  useEffect(() => {
    const prev = lastSel.current != null ? markers.current.get(lastSel.current) : null;
    if (prev?.pin) prev.setIcon(pinIcon(prev.pin, false)).setZIndexOffset(0);
    const bi = selected != null ? ds.tenders[selected].bi : null;
    const cur = bi != null ? markers.current.get(bi) : null;
    if (cur?.pin) cur.setIcon(pinIcon(cur.pin, true)).setZIndexOffset(1000);
    lastSel.current = bi;
  }, [selected, rows, ds]);

  useEffect(() => {
    const t = setTimeout(() => map.current?.invalidateSize(), 250);
    return () => clearTimeout(t);
  }, [selected]);

  const byLens = useMemo(() => {
    const n: Record<Lens, number> = { open_renewal: 0, new_field: 0, new_buyer: 0, watch: 0 };
    for (const t of rows) for (const l of t.lens) n[l]++;
    return n;
  }, [rows]);
  const exact = (stats.prec.address ?? 0) + (stats.prec.postcode ?? 0);

  return (
    <div className={`explore${selected != null ? " has-detail" : ""}`}>
      <FilterRail facets={facets} total={rows.length} />
      <div className="content map-content">
        <LensCards counts={facets.lens} rows={noLens} />
        <section className="panel map-panel" aria-label="Map of predicted calls">
          <div className="panel-head">
            <MapPin size={18} aria-hidden style={{ color: "var(--primary)" }} />
            <h2>
              {stats.calls.toLocaleString("en")} calls at {stats.buyers.toLocaleString("en")} buyers
            </h2>
            <span className="helper" style={{ margin: 0 }}>
              One pin per buyer; the number is its calls. Rings merge nearby buyers: click to zoom in. Names show from zoom {LABEL_ZOOM}.
            </span>
          </div>
          <div className="map-box" ref={box} />
          <div className="map-legend" aria-label="Legend">
            {LENSES.map((l) => (
              <span key={l} style={{ "--c": LENS_META[l].color } as CSSProperties}>
                <i />
                {LENS_META[l].label} <b className="num">{byLens[l].toLocaleString("en")}</b>
              </span>
            ))}
            <span className="helper" style={{ margin: 0 }}>
              {exact.toLocaleString("en")} of {stats.buyers.toLocaleString("en")} buyers sit at their street address or postcode (from TED notices,
              geocoded with OpenStreetMap); the rest at their city or region centre.
              {stats.outside ? ` ${stats.outside} calls are in territories outside mainland Europe: zoom out or pan to see them.` : ""}
            </span>
          </div>
        </section>
      </div>
      {selected != null && ds.tenders[selected] && <TenderDetail t={ds.tenders[selected]} key={selected} />}
    </div>
  );
}

function popup(p: BuyerPin, groupLabel: Map<string, string>, open: (i: number) => void, map?: L.Map | null): HTMLElement {
  const el = document.createElement("div");
  el.className = "tf-popup";
  el.innerHTML = `
    <div class="tf-pop-title">${esc(p.name)}</div>
    <div class="tf-pop-sub">${p.calls.length} predicted call${p.calls.length > 1 ? "s" : ""} · placed at its ${esc(PRECISION_LABEL[p.prec] ?? p.prec)}</div>`;
  const list = document.createElement("div");
  list.className = "tf-pop-list";
  for (const t of p.calls.slice(0, 8)) {
    const b = document.createElement("button");
    b.className = "tf-pop-call";
    b.innerHTML = `
      <span class="tf-pop-badge" style="--c:${LENS_HEX[t.lens[0]]}">${esc(t.lens[0] === "new_buyer" && t.pre ? "Pre-medtech" : LENS_META[t.lens[0]].label)}</span>
      <span class="tf-pop-g">${esc(t.g === "any" ? "Any medtech" : `${t.g} ${groupLabel.get(t.g) ?? ""}`)}</span>
      <span class="tf-pop-meta">call ${pct(t.p12)} · ${esc(windowLabel(t))} · ${t.keep == null ? "no incumbent" : `incumbent keeps ${pct(t.keep)}`}${t.v ? ` · ${eur(t.v)}` : ""}</span>`;
    b.onclick = () => {
      open(t.i);
      map?.closePopup();
    };
    list.appendChild(b);
  }
  el.appendChild(list);
  if (p.calls.length > 8) {
    const more = document.createElement("div");
    more.className = "tf-pop-sub";
    more.textContent = `+${p.calls.length - 8} more: filter the Opportunities table by this buyer`;
    el.appendChild(more);
  }
  return el;
}
