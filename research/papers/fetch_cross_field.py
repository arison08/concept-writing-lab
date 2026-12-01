"""Download the papers cited in research/cross_field_ideas.md into research/papers/cross_field/.

Usage:  python3 -I research/papers/fetch_cross_field.py
Skips files already present and valid. Every file must start with %PDF; anything else is deleted and reported.
Requests are spaced 3 s apart (arXiv's guidance for automated access). Open-access PubMed Central articles are
fetched through Europe PMC's PDF renderer, because PMC itself refuses scripted downloads.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "cross_field"
UA = "Mozilla/5.0 (compatible; research-paper-fetcher/1.0)"


def arxiv(i):
    return f"https://arxiv.org/pdf/{i}"


def epmc(pmc):
    return f"https://europepmc.org/articles/{pmc}?pdf=render"


def epmc_backend(pmc):
    return f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmc}&blobtype=pdf"


# key -> (title, list of candidate URLs)
PAPERS = {
    "path_features_lakshminarayanan2020": ("Neural Path Features and Neural Path Kernel: the role of gates", [arxiv("2006.10529")]),
    "relu_duality_lakshminarayanan2021": ("Disentangling deep neural networks with rectified linear units using duality", [arxiv("2110.03403")]),
    "tropical_geometry_zhang2018": ("Tropical Geometry of Deep Neural Networks (Zhang, Naitzat, Lim)", [arxiv("1805.07091")]),
    "tropical_approach_charisopoulos2018": ("A Tropical Approach to Neural Networks with Piecewise Linear Activations", [arxiv("1805.08749")]),
    "gated_linear_networks_saxe2022": ("The Neural Race Reduction: Dynamics of Abstraction in Gated Networks", [arxiv("2207.10430")]),
    "high_order_epistasis_sailer2017": ("Detecting High-Order Epistasis in Nonlinear Genotype-Phenotype Maps (Sailer & Harms, Genetics 2017)", ["https://www.biorxiv.org/content/10.1101/072256v1.full.pdf", "https://www.biorxiv.org/content/10.1101/072256v2.full.pdf", epmc_backend("PMC5340324")]),
    "global_epistasis_model_2018": ("Inferring the shape of global epistasis (Otwinowski, McCandlish, Plotkin, PNAS 2018)", ["https://www.pnas.org/doi/pdf/10.1073/pnas.1804015115", "https://www.biorxiv.org/content/10.1101/278630v1.full.pdf", epmc_backend("PMC6094095")]),
    "global_specific_epistasis_2023": ("The simplicity of protein sequence-function relationships (bioRxiv 2023)", ["https://www.biorxiv.org/content/10.1101/2023.09.02.556057v1.full.pdf", "https://www.biorxiv.org/content/10.1101/2023.09.02.556057v2.full.pdf", "https://www.biorxiv.org/content/10.1101/2023.09.02.556057v3.full.pdf", epmc_backend("PMC10508729")]),
    "deep_coupling_scanning_elife34300": ("Coevolution-based inference of amino acid interactions underlying protein function (eLife 2018; double-mutant cycles)", ["https://cdn.elifesciences.org/articles/34300/elife-34300-v2.pdf", "https://cdn.elifesciences.org/articles/34300/elife-34300-v1.pdf"]),
    "bicoherence_gravitational_waves_2024": ("Identifying noise transients from nonlinear couplings (bicoherence)", [arxiv("2401.17495")]),
    "cross_bicoherence_neuro_2024": ("Detection of quadratic phase coupling by cross-bicoherence and spectral Granger causality (Sci Rep 2024)", ["https://www.nature.com/articles/s41598-024-59004-8.pdf", epmc_backend("PMC11372163")]),
    "turbulence_triads_bispectrum": ("Identification of triadic phase coupling in wall-bounded turbulence", [arxiv("2511.13566")]),
    "controllability_metrics_pasqualetti2014": ("Controllability Metrics, Limitations and Algorithms for Complex Networks", [arxiv("1308.1201")]),
    "actuator_placement_2019": ("Actuator Placement for Optimizing Network Performance under Controllability Constraints", [arxiv("1903.08120")]),
    "nonlinear_min_energy_control_2026": ("Minimum-energy control of nonlinear control-affine systems", [arxiv("2603.17933")]),
    "hybrid_zonotope_cnn_reachability_2025": ("Efficient Reachability Analysis for CNNs Using Hybrid Zonotopes", [arxiv("2503.10840")]),
    "polynomial_zonotopes_kochdumper2022": ("Open- and Closed-Loop NN Verification using Polynomial Zonotopes", [arxiv("2207.02715")]),
    "drug_synergy_reference_models_2019": ("Additive Dose Response Models: Defining Synergy (Frontiers in Pharmacology 2019)", ["https://www.frontiersin.org/articles/10.3389/fphar.2019.01384/pdf", "https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2019.01384/pdf"]),
    "spex_sparse_interactions_2025": ("SPEX: Scaling Feature Interaction Explanations for LLMs", [arxiv("2502.13870")]),
    "epistatic_net_2021": ("Epistatic Net: spectral regularization with sparse epistasis (Nature Communications 2021)", [epmc_backend("PMC8410946"), "https://www.nature.com/articles/s41467-021-25371-3.pdf", epmc("PMC8410946")]),
    "compressed_sensing_epistasis_2021": ("On the sparsity of fitness functions and implications for learning (Brookes, Aghazadeh, Listgarten, PNAS 2022)", ["https://escholarship.org/content/qt60c7m5gv/qt60c7m5gv.pdf", epmc_backend("PMC8740588")]),
    "global_epistasis_dense_spectra_2023": ("Contrastive losses as generalized models of global epistasis", [arxiv("2305.03136")]),
    "phase_harmonics_mallat2018": ("Phase Harmonic Correlations and Convolutional Neural Networks", [arxiv("1810.12136")]),
    "phase_collapse_guth2021": ("Phase Collapse in Neural Networks", [arxiv("2110.05283")]),
    "subunit_model_vintch2015": ("A Convolutional Subunit Model for Neuronal Responses in Macaque V1", [epmc_backend("PMC4635132"), "https://www.jneurosci.org/content/jneuro/35/44/14829.full.pdf", "https://www.cns.nyu.edu/pub/lcv/vintch14.pdf", epmc("PMC4635132")]),
    "describing_functions_gelb_ch5": ("Gelb, Applied Optimal Estimation / describing functions, ch. 5 (MIT OCW)",
                                      ["https://ocw.mit.edu/courses/16-30-estimation-and-control-of-aerospace-systems-spring-2004/"
                                       "31381c04afcbfed96604672917330cf5_gelb_ch5_ocr.pdf"]),
    "volterra_oscillators_berkeley1981": ("Volterra-series analysis of oscillators (Berkeley ERL M81/21)",
                                          ["https://www2.eecs.berkeley.edu/Pubs/TechRpts/1981/ERL-m-81-21.pdf"]),
    "volterra_cnn_li2022": ("Toward Understanding CNNs from Volterra Convolution Perspective", [arxiv("2110.09902")]),
    "volterra_neural_networks_2019": ("Volterra Neural Networks (VNNs)", [arxiv("1910.09616")]),
    "mean_dimension_nn_2022": ("The Mean Dimension of Neural Networks: what causes the interaction effects?", [arxiv("2207.04890")]),
    "sobol_tensor_trains_2017": ("Sobol Tensor Trains for Global Sensitivity Analysis", [arxiv("1712.00233")]),
    "shapley_taylor_2020": ("The Shapley Taylor Interaction Index", [arxiv("1902.05622")]),
    "faith_shap_2022": ("Faith-Shap: The Faithful Shapley Interaction Index", [arxiv("2203.00870")]),
    "pid_synergy_proca2022": ("Synergistic information supports modality integration and flexible learning", [arxiv("2210.02996")]),
    "distributed_alignment_search_2023": ("Finding Alignments Between Interpretable Causal Variables and Distributed Representations", [arxiv("2303.02536")]),
    "nonlinear_representation_dilemma_2025": ("The Non-Linear Representation Dilemma", [arxiv("2507.08802")]),
    "iou_net_2018": ("Acquisition of Localization Confidence for Accurate Object Detection (IoU-Net)", [arxiv("1807.11590")]),
    "nwd_tiny_objects_2021": ("A Normalized Gaussian Wasserstein Distance for Tiny Object Detection", [arxiv("2110.13389")]),
    "atss_2020": ("Bridging the Gap Between Anchor-based and Anchor-free Detection (ATSS)", [arxiv("1912.02424")]),
    "sahi_2022": ("Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection", [arxiv("2202.06934")]),
    "editing_classifier_santurkar2021": ("Editing a classifier by rewriting its prediction rules", [arxiv("2112.01008")]),
    "unadversarial_examples_2021": ("Unadversarial Examples: Designing Objects for Robust Vision", [arxiv("2012.12235")]),
    "controversial_stimuli_2020": ("Controversial stimuli: pitting neural networks against each other", [arxiv("1911.09288")]),
    "deep_learning_theory_roberts_yaida": ("The Principles of Deep Learning Theory (book)", [arxiv("2106.10165")]),
}


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index, failed = {}, []
    for key, (title, urls) in PAPERS.items():
        dest = OUT / f"{key}.pdf"
        if dest.exists() and dest.read_bytes()[:4] == b"%PDF":
            index[key] = {"title": title, "file": dest.name, "url": urls[0], "bytes": dest.stat().st_size}
            continue
        got = None
        for url in urls:
            try:
                data = fetch(url)
            except Exception as e:                      # network errors are reported, not fatal
                print(f"  {key}: {url} failed: {e}", flush=True)
                time.sleep(3)
                continue
            time.sleep(3)
            if data[:4] == b"%PDF":
                got = (url, data)
                break
            print(f"  {key}: {url} did not return a PDF ({data[:40]!r})", flush=True)
        if got:
            dest.write_bytes(got[1])
            index[key] = {"title": title, "file": dest.name, "url": got[0], "bytes": len(got[1])}
            print(f"ok   {key} ({len(got[1]) // 1024} KB)", flush=True)
        else:
            failed.append(key)
            print(f"FAIL {key}", flush=True)
    (OUT / "index.json").write_text(json.dumps({"papers": index, "failed": failed}, indent=1) + "\n")
    print(f"{len(index)} PDFs, {len(failed)} failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
