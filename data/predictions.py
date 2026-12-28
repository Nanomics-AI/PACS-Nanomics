"""只读复原同一模拟掩码下的模型预测和技术偏移。"""
import numpy as np
import pandas as pd

from data.simulation import inputs, fingerprint
from simulation.sim_imputation import read_mask


def load_predictions(root, case, tested):
    """按指定的 PACS 版本读取预测，同时核对参考模型的遮蔽输入。"""
    y, meta, _, _, cfg = inputs(root)
    mask = read_mask(root / "masks", case, y, meta)
    masked = y.mask(mask.ne(0))
    digest = fingerprint(masked)
    study = meta.role.eq("study")
    observed = masked.loc[study]
    missing = observed.isna().to_numpy()
    predictions = {}
    med = masked.median(axis=1)
    shift = med - med.median()
    native = root / case / "omicsGMF/omicsGMF"
    def read(key):
        """按标准进样和蛋白顺序读取参考模型矩阵。"""
        df = pd.read_csv(native / (key + ".csv"), index_col=0)
        df.index = df.index.astype(str)
        if not df.index.equals(y.index) or not df.columns.equals(y.columns):
            raise ValueError(f"{case} 的参考矩阵顺序不符")
        return df
    np.testing.assert_allclose(read("matrix").add(shift, axis=0), masked, atol=1e-8, rtol=0)
    predictions["omicsGMF"] = read("predicted").loc[study], read("technical_offsets").add(shift, axis=0).loc[study]
    for arm in tested:
        with np.load(root / "factorial" / case / (arm + ".npz")) as saved:
            if saved["digest"].item() != digest:
                raise ValueError(f"{arm} 与参考输入不符")
            joint = pd.DataFrame(saved["joint"], index=observed.index, columns=y.columns)
            offset = observed.to_numpy() - joint.to_numpy()
            offset[missing] = saved["offsets"]
            offsets = pd.DataFrame(offset, index=observed.index, columns=y.columns)
            values = joint.to_numpy(copy=True)
            values[missing] = saved["conditional"]
            frame = pd.DataFrame(values, index=observed.index, columns=y.columns)
            original = saved["original_conditional"] if "original_conditional" in saved else None
            predictions[arm] = frame, offsets, joint, original
    return y.loc[study], meta.loc[study], mask.loc[study], predictions, cfg
