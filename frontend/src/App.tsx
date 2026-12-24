import { HashRouter, Route, Routes } from "react-router-dom";
import { PageShell } from "./components/layout/PageShell";
import { BigPicturePage } from "./pages/BigPicturePage";
import { BiodiversityPage } from "./pages/BiodiversityPage";
import { HomePage } from "./pages/HomePage";
import { MissingPage } from "./pages/MissingPage";
import { PlaceholderPage } from "./pages/PlaceholderPage";
import { Mission02Page } from "./pages/Mission02Page";
import { MISSION02_NAV } from "./theme/tokens";
import { Mission02OverviewPage } from "./pages/Mission02OverviewPage";
import { FalsificationPage } from "./pages/FalsificationPage";
import { EvidenceLabPage } from "./pages/EvidenceLabPage";

export default function App() {
  return (
    <HashRouter>
      <PageShell>
        <Routes>
          <Route path="/lab" element={<EvidenceLabPage />} />
          <Route path="/mission02" element={<Mission02OverviewPage />} />
          <Route path="/mission02/falsification" element={<FalsificationPage />} />
          {MISSION02_NAV.filter((item) => item.path !== "/mission02" && item.path !== "/mission02/falsification" && item.path !== "/lab").map((item) => (
            <Route key={item.path} path={item.path} element={<Mission02Page path={item.path} />} />
          ))}
          <Route path="/" element={<HomePage />} />
          <Route path="/big-picture" element={<BigPicturePage />} />
          <Route path="/missing" element={<MissingPage />} />
          <Route path="/biodiversity" element={<BiodiversityPage />} />
          <Route
            path="/investigate"
            element={
              <PlaceholderPage
                eyebrow="Section E · Field-Verification Planning"
                title="Where Should We Investigate?"
                purpose="Present the resource-constrained 30-unit field-verification plan with an honest schematic regional layout and plain-language site priorities."
                plannedFeatures={[
                  "Separate operational BLIND and validation CAL tabs",
                  "Schematic regional layout (no fabricated GPS map)",
                  "Site-level priority, cost, and rationale panel",
                  "Baseline strategy comparison & robustness checks",
                ]}
                scientificNote="GPS coordinates are not supplied in the dataset. BLIND and CAL are alternative 30-unit plans and will never be combined into 60 units."
              />
            }
          />
          <Route
            path="/evidence"
            element={
              <PlaceholderPage
                eyebrow="Section F · Methods & Audit Trail"
                title="Scientific Evidence"
                purpose="Offer judges and reviewers transparent access to validation metrics, audit disclosures, claim boundaries, glossary definitions, and dataset SHA-256 provenance."
                plannedFeatures={[
                  "Nested validation metrics and calibration trail",
                  "Full Stage 9, 9.1, 10 & 11 disclosures",
                  "Demonstrated vs model-dependent claim matrix",
                  "Plain-language glossary and file checksum list",
                ]}
                scientificNote="This page will preserve every scientific limitation and never expose hidden ground-truth labels."
              />
            }
          />
          <Route path="*" element={<HomePage />} />
        </Routes>
      </PageShell>
    </HashRouter>
  );
}
