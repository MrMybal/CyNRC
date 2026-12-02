# GitHub Actions

The workflow builds CPU targets on Windows and Ubuntu, compiles Vulkan/Slang targets on Ubuntu and runs the CPU tests from that GPU-enabled build. GPU quality tests run locally on a compatible Vulkan device rather than on a hosted GPU runner.

## Private CyNNL dependency

The workflow checks out the sibling `${github.repository_owner}/CyNNL` repository. A repository-scoped `GITHUB_TOKEN` cannot read a different private repository.

For a private CyNNL repository, create a fine-grained GitHub token restricted to that repository with **Contents: read-only**, then add it to CyNRC as an Actions repository secret named **`CYNNL_READ_TOKEN`** under **Settings → Secrets and variables → Actions**. The workflow uses this secret only for the dependency checkout, without persisting its credentials. If CyNNL is public, the default token is sufficient.

Once the secret is configured, rerun the workflow or use **Actions → CyNRC CI → Run workflow** on `main`. Fork pull requests do not receive repository secrets; they cannot build a private dependency through this workflow without a separate trusted build.
