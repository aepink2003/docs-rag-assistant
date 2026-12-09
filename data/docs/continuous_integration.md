# Continuous Integration and Testing

Continuous integration, or CI, runs automated checks every time code is pushed to a shared repository. A CI service such as GitHub Actions reads a workflow file, starts a clean machine, installs the project's dependencies, and runs the test suite. If any test fails, the change is marked as failing before it can be merged.

Unit tests check one small piece of code in isolation. A test that depends on a large model download or a live network connection is slow and fragile, so tests often replace those parts with small fake objects. Test coverage measures the share of code lines that run during the tests. High coverage does not prove the code is correct, but low coverage shows where nothing is checked.

Docker packages an application with its dependencies into a container so it runs the same way on any machine. Teams use containers to make training and data pipelines reproducible, because the exact versions of every library are fixed inside the image.
