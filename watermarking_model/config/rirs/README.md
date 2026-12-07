# RIR split for the telephony channel

Paths in the manifests are relative to the unpacked OpenSLR SLR28 archive
(`rirs_noises.zip` -> `RIRS_NOISES/`):

```bash
bash scripts/download_data.sh ./data     # also fetches SLR28 into ./data/RIRS_NOISES
# or by hand:
curl -L -O https://www.openslr.org/resources/28/rirs_noises.zip && unzip rirs_noises.zip
```

Point `optimize.rir_root` in the train config, or the `RTSW_RIR_ROOT`
environment variable (training and evaluation), at that directory.

| Manifest | Used for | Contents |
|---|---|---|
| `train_sim.txt` | training (`optimize.rir_train_list`) | 2,000 **simulated** RIRs: 5 from each of the 200 small and 200 medium rooms |
| `test_real.txt` | evaluation, attacks 35/38 (`RTSW_TEST_RIR_LIST`) | all 325 **measured** RIRs (REVERB 2014, RWCP, Aachen AIR), first channel |

The two sets share no file, no room and no corpus: training never sees a
measured RIR. The VOiCES RIR used by attacks 30/37 (torchaudio tutorial asset)
is in neither list, so it is held out as well.

Every RIR is prepared by `distortions/rir_bank.py`: resampled to the method's
rate, trimmed to start at the direct-path onset, cut to 0.30 s, L2-normalised,
and applied causally (`mode="full"` truncated to the input length).
