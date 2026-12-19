"""Write the submission BOM PDF, including the system write-up."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "Hangar_Scan_BOM_and_Writeup.pdf"

ROWS = [
    ["Item", "Make and model", "Qty", "Unit USD", "Extended", "Source", "Notes and premium-hardware justification"],
    ["Terrestrial laser scanner", "FARO Focus S70, pre-owned", "4", "18500", "74000", "Echo Surveying / eBay", "Premium: 3D accuracy 2 mm at 10 m and 3.5 mm at 25 m, 70 m range. Four catwalk units find any object and give a hangar-frame cloud. Pre-owned price is about half of a new unit."],
    ["Catwalk isolation mounts", "Steel/aluminum brackets", "4", "750", "3000", "Engineering estimate", "Bolts the scanners to the existing 12 m catwalk so the extrinsics stay fixed."],
    ["Laser line profiler", "LMI Gocator 2490", "1", "14343", "14343", "Stemmer Imaging", "Premium: 1920 points per profile, 370 Hz, 0.39-2.0 m FOV, 0.35-1.875 m working band. One 2 m profiler covers the discovered footprint with fewer crane passes than a 1 m unit."],
    ["Sensor-head IMU", "Movella Xsens MTi-630R", "1", "1990", "1990", "SparkFun", "Measures roll, pitch, and heading on the suspended head."],
    ["Bridge and trolley lasers", "SICK DL100", "2", "4064", "8128", "RS / Motion World", "Measures bridge X and trolley Y against wall reflectors."],
    ["Head lasers", "SICK DL100", "2", "4064", "8128", "RS / Motion World", "Premium: measures the sensor head itself. A blocked reflector falls back to the bridge pair. Two extra units cost $8,128 and remove most of the swinging-head XY error that otherwise puts side points outside 3 mm."],
    ["Wall reflectors", "Survey targets at (39.7, 0, 2) and (0, 35.7, 2)", "2", "150", "300", "Engineering estimate", "Fixed hangar targets for the head lasers."],
    ["Hoist encoder", "SICK AFM60", "1", "900", "900", "Engineering estimate", "Absolute Z payout if the facility hoist has no encoder."],
    ["Anti-sway reeving", "4-fall inverted-pyramid kit", "1", "12000", "12000", "Engineering estimate", "Reduces pendulum sway and yaw on the suspended head."],
    ["Crane-head battery", "24 V 50 Ah LiFePO4 + charger", "1", "450", "450", "Engineering estimate", "1.28 kWh pack. Gocator draw is 13 W. Charge time is a pack estimate of about 4 h."],
    ["Mobile robot", "MiR250", "1", "65000", "65000", "Origin of Bots / surplus listings", "Premium: 250 kg payload, 2 m/s, 0.30 m deck, onboard safety lidars. Runtime up to 13 h at max payload; 10-90% charge in 52 min on MiR Charge 48V."],
    ["Cobot arm", "Universal Robots UR10e, pre-owned", "1", "34000", "34000", "Half Price Robots", "Premium: 1.30 m reach, 12.5 kg payload. Pre-owned saves about $14.6k versus new. The arm is mains or DC powered; the onboard bank below supplies the mobile case."],
    ["Structured-light camera", "Zivid 2+ LR110", "1", "13909", "13909", "Stemmer Imaging", "Premium: 0.26 mm precision at 1.10 m, FOV 1.09 x 0.85 m, working distance 0.70-1.70 m. Needed for low sides the crane cannot see."],
    ["Camera mount and cables", "Zivid on-arm mount + dress pack", "1", "768", "768", "shop.zivid.com", "Official flange mount and cabling."],
    ["Arm and camera battery", "2x 48 V 100 Ah LiFePO4 + inverter", "1", "4500", "4500", "Shop Solar Kits / estimate", "10.2 kWh bank. UR10e typical draw is about 350 W. Runtime is several hours; charge time depends on the charger and is estimated at 4-6 h."],
    ["Industrial GPU compute", "Neousys Nuvo-9160GC + RTX 2000 Ada", "1", "3358", "3358", "Coast IPC / CDW", "Runs capture, registration, and the viewer."],
    ["Industrial network", "10GbE switch + Wi-Fi clients + AP", "1", "3526", "3526", "Zoro / estimate", "Links catwalk, crane head, and MiR."],
    ["Safety and calibration", "Wireless e-stop, Zivid board, targets", "1", "2312", "2312", "Zivid / Automate.org", "Safety stop and hand-eye calibration hardware."],
    ["Integration and fabrication", "MiR deck, crane frame, load test", "1", "16000", "16000", "Engineering estimate", "Mounts, cabling, and a crane load test after re-reeving."],
]


def _styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=10))
    styles.add(ParagraphStyle(name="Tiny", parent=styles["BodyText"], fontSize=7, leading=9))
    styles.add(ParagraphStyle(name="H", parent=styles["Heading2"], fontSize=12, leading=15, spaceBefore=10))
    return styles


def main() -> None:
    styles = _styles()
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=landscape(letter),
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
    )
    story = [
        Paragraph("GrayMatter Robotics — Hangar Scan Challenge", styles["Title"]),
        Paragraph("Hardware bill of materials and system write-up", styles["Heading2"]),
        Paragraph(
            "Prepared by Jeramaya Gramby. Submission ID A9BR53. Prices are USD from public listings or engineering estimates, December 2026. "
            "Perception sensors: 6 of 20 (4 FARO Focus S70, 1 Gocator 2490, 1 Zivid 2+ LR110). "
            "The two head lasers and two bridge lasers are pose sensors, not extra perception sensors. "
            "Point-estimate total: $266,612, including the head-laser pair and wall reflectors. The existing hangar crane and catwalks are excluded.",
            styles["Small"],
        ),
        Spacer(1, 8),
        Paragraph("1. Hardware bill of materials", styles["H"]),
    ]
    table_data = []
    for i, row in enumerate(ROWS):
        if i == 0:
            table_data.append(row)
        else:
            table_data.append(
                [
                    Paragraph(row[0], styles["Tiny"]),
                    Paragraph(row[1], styles["Tiny"]),
                    row[2],
                    row[3],
                    row[4],
                    Paragraph(row[5], styles["Tiny"]),
                    Paragraph(row[6], styles["Tiny"]),
                ]
            )
    table = Table(table_data, colWidths=[1.3 * inch, 1.7 * inch, 0.4 * inch, 0.7 * inch, 0.75 * inch, 1.3 * inch, 3.6 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2a37")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9aa7b5")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(table)
    story.append(Paragraph("2. Assumptions", styles["H"]))
    story.append(
        Paragraph(
            "Facility crane and catwalks are existing equipment. Freight, tax, duties, and commissioning labor are excluded. "
            "Custom structures use tentative estimates. Battery figures: FARO Focus S70 service life 4.5 h at 25 W scanning, charging at 80 W; "
            "FARO does not publish a charge duration, so a full charge is estimated at about 2 h from pack energy and charge power. "
            "MiR250: up to 13 h at maximum payload, 10-90% charge in 52 min. Crane-head pack 1.28 kWh. Arm/camera bank 10.2 kWh.",
            styles["Small"],
        )
    )
    story.append(Paragraph("3. System write-up", styles["H"]))
    story.append(Paragraph("3.1 Architecture", styles["Heading3"]))
    story.append(
        Paragraph(
            "Three tiers share the hangar frame. Tier 1 is four FARO Focus S70 scanners on the 12 m catwalk corners. "
            "Tier 2 is one Gocator 2490 on the existing crane, with an Xsens IMU, bridge lasers, and a head-laser pair aimed at wall reflectors. "
            "Tier 3 is a MiR250, a UR10e, and a Zivid 2+ LR110 for low sides. "
            "truth_sim/ is the only code that loads the object mesh. It casts noisy sensor rays, applies pose noise, and checks collisions. "
            "pipeline/ sees noisy points, noisy pose estimates, and the hangar STL. executor.py is the only bridge. "
            "The pipeline wall rejects any pipeline file that mentions truth_sim, b787, or object.stl.",
            styles["Small"],
        )
    )
    story.append(Paragraph("3.2 Scan strategy", styles["Heading3"]))
    story.append(
        Paragraph(
            "The four catwalk scanners run first and discover the object from the hangar. "
            "The crane then flies a floor-calibration patch, top strips over the discovered footprint, and four side strips. "
            "The arm parks beside each low face and captures Zivid views. "
            "The same planner settings are used for every object. Draft spacing is a wiring check. Metrology spacing is the scored setting. "
            "A genetic search over planner geometry was started on the validation models and then stopped before any setting was promoted. Live metrology settings are the current planner defaults.",
            styles["Small"],
        )
    )
    story.append(Paragraph("3.3 Position estimation", styles["Heading3"]))
    story.append(
        Paragraph(
            "The pipeline never reads simulator ground truth. Catwalk scanners are treated as fixed in the hangar. "
            "The crane pose is a noisy estimate: head lasers measure X and Y against the wall reflectors when those shots are clear; a blocked axis falls back to the bridge lasers and the swinging-head error. "
            "The arm pose uses the MiR/UR prior with the published mount sigmas. "
            "Each sweep is then leveled to the known floor z = 0. Floor ICP observes roll, pitch, and Z. A flat floor cannot observe XY or yaw, so those components are removed.",
            styles["Small"],
        )
    )
    story.append(Paragraph("3.4 Registration and merge", styles["Heading3"]))
    story.append(
        Paragraph(
            "Crane sweeps are leveled on the floor and merged in the hangar frame. "
            "A Zivid view is registered to a local crop of the already exported crane cloud: coarse point-to-point ICP, then point-to-plane ICP with a Tukey kernel. "
            "The view is exported only if the lock is stable. Otherwise the 2.4 mm pose gate withholds it. "
            "Hangar returns are removed with the known hangar mesh. The submitted file is one binary PLY of object points.",
            styles["Small"],
        )
    )
    story.append(Paragraph("3.5 Measured validation results", styles["Heading3"]))
    story.append(
        Paragraph(
            "Metrology, head-and-bridge pose model, seed 7, zero collisions on every listed run. "
            "Coverage is the fraction of surface samples with a submitted point within 3 mm. "
            "Vector W8 20.8% / RMS 2.49 mm / 358 s. Cadillac Cien 19.5% / 2.41 mm / 360 s. "
            "Coth surface 49.8% / 1.25 mm / 345 s. Math surface A 25.5% / 5.42 mm / 390 s. "
            "Aston Martin Lagonda 20.2% / 2.33 mm / 364 s. R3air sweeper 4.2% / 4.77 mm / 399 s. "
            "Math surface B 32.0% / 2.95 mm / 318 s. "
            "The sample 787 was run only in draft as a wiring check: coverage 0.0%, RMS 5.47 mm, 0 collisions. Draft spacing is too coarse to score at 3 mm. "
            "Coth and math-surface upward coverage is 0% because the scorer labels the floor-facing underside as upward; that underside is not visible to these sensors.",
            styles["Small"],
        )
    )
    story.append(Paragraph("3.6 Local run and viewer", styles["Heading3"]))
    story.append(
        Paragraph(
            "Install requirements, then run executor.py on an STL. The viewer serves the hangar, timeline, sensor path, field of view, reflector marks, collision marks, and PLY download. "
            "An uploaded STL starts an autonomous scan and writes scan.ply. Playback has a fast-forward control.",
            styles["Small"],
        )
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story)
    print(OUT)


if __name__ == "__main__":
    main()
