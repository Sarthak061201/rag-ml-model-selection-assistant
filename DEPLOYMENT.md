# Deploy the public ModelLens demo

[Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud) provides free hosting. This configuration needs no inference account or paid service.

## First deployment

1. After reviewing and pushing the public files to GitHub, sign in to [Community Cloud](https://share.streamlit.io/) with GitHub access. Choose **Create app** and the option for an existing app.
2. Select repository `Sarthak061201/rag-ml-model-selection-assistant`, branch `main`, main file `app.py`.
3. In **Advanced settings**, select Python **3.14** to match the tested environment. Leave Secrets empty for the default demo, or set only this top-level TOML value.

   ```toml
   MODELLENS_MODE = "demo"
   ```

4. Choose **Deploy**. Verify public visibility in the app's sharing settings and open the assigned URL in a signed-out window. Keep development mode and NVIDIA credentials off the public service.
5. Confirm **Public Demo Mode** and the absence of a generation button. Search for *balanced accuracy*, expand a source, open a prewritten example and check Knowledge Base, Evaluation and About. Use the assigned URL only after verification.

See the official [deployment steps](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [secrets guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

## Updates and troubleshooting

- Push reviewed updates to the selected branch. Check the build logs and repeat the smoke test. For a fresh build, use the workspace menu beside the app and confirm [Reboot](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/reboot-your-app). This interrupts active sessions.
- For install errors, confirm root-level `requirements.txt` and Python 3.14. [Changing Python versions](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python) requires deleting and redeploying the hosted app. Record its settings first.
- For missing content, verify exact filename case in GitHub, including `data/passages.json`, `evaluation/benchmark.json`, all three JSON files in `evaluation/results/`, `EVALUATION.md`, `SCIKIT-LEARN-LICENSE.txt`, `lens.svg`, `style.css` and `.streamlit/config.toml`. Never upload private evaluation files.
- If live generation appears, restrict access immediately, remove any provider key, revoke exposed credentials, set the demo value above and reboot. Check the public interface again before sharing. Keep logs and secrets private.
