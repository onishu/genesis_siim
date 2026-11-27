# genesis_siim

布やタオルなど、変形する物体のシミュレーションを置く場所です。剛体の把持、コンベア、ペグインホールは MuJoCo 側（[mujoco_sim](https://github.com/onishu/mujoco_sim)）で通しています。

ロボット構成は MuJoCo 側と揃えます。

- ロボットは Franka Research 3。単腕の布と、双腕の関節動作がある。
- グリッパは Robotiq 2F-85。Menagerie のモデルをフランジ `fr3v2_link8` に固定する。
- 単腕のカメラは左右の俯瞰 2 台（垂直 42°）と手首 1 台（垂直 58°）。双腕は頭 1 台（垂直 57°）と手首 2 台。解像度は 640×480。
- 言語指示はまだ付けない。

モデル本体は `mujoco_sim` の Menagerie 取得先を読みます。先にそちらで `python scripts/fetch_assets.py` を実行しておきます。

## 環境

Python 3.12。PyTorch は CUDA 12.6 のホイールを先に入れます。このマシンのドライバは 565 なので、CUDA 12.8 向けのホイールは使いません。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.9.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

## タオルを台に落とす

40 cm × 28 cm の布を作業台の上から落とし、腕は関節目標で一度引いてから戻します。

```bash
python scripts/drape_towel.py
```

映像は `outputs/drape_towel/` に出ます。布が台の上に残らない、または腕がほとんど動かないと異常終了します。

このマシンでは、布は高さ 22 cm から台の上（約 4 mm）まで落ち、40 cm × 28 cm のまま残ります。腕の関節は最大約 1.2 rad 動いて戻ります。

## タオルの端を掴んで持ち上げる

布が台に落ちたあと、指を下に向けてロボット側の端へ下ろし、閉じます。Genesis の布は剛体に押されるだけで、摩擦では挟めません。指のあいだ（指先から半径 4 cm）に入った粒子を指のリンクへ固定してから持ち上げます。

```bash
python scripts/grasp_towel.py
```

映像は `outputs/grasp_towel/` に出ます。端が 6 cm 以上上がらない、または端以外の布が一緒に持ち上がって垂れないと異常終了します。

このマシンでは、端は約 21 cm 上がり、反対側との高低差は約 18 cm です。

## タオルを半分に折る

布が台に落ちたあと、ロボット側の端を持って奥の半分の上へ運び、手を離します。Genesis の布は剛体と摩擦せず、折り目を戻そうとするので、奥の縁は台に残したままにします。指の開閉は布の端に沿う向きです。

```bash
python scripts/fold_towel.py
```

映像は `outputs/fold_towel/` に出ます。端が中央を越えない、横に広がる、または半分の幅まで重ならないと異常終了します。

このマシンでは、40 cm だった奥行きの中央 8 割が約 16 cm まで重なり、手は布から離れます。奥の縁の粒子は固定したままです。

## 双腕を動かす

MuJoCo 側と同じ公式の取り付け位置に、FR3 と 2F-85 を2組置きます。カメラも同じで、頭と両手首です。保存する映像には正面からの視点も足します。布は置かず、剛体との接触計算も切ります。左右の腕は同じ関節目標で前へ出て戻ります。マウントが鏡像なので、動きも鏡像です。

```bash
python scripts/move_duo.py
```

映像は `outputs/move_duo/` に出ます。どちらかの腕がほとんど動かない、グリッパ同士が 8 cm より近づく、またはグリッパが台の高さまで降りると異常終了します。

このマシンでは、両腕の関節が約 1.2 rad 動いて戻ります。グリッパの間隔は 53 cm より狭くならず、高さは 51 cm より下がりません。

## まだ入れていないもの

- 言語指示と方策学習
- 双腕での布
