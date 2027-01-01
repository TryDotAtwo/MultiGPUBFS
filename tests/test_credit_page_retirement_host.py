import pathlib
import shutil
import subprocess
import pytest


def test_credit_page_retirement_host(tmp_path):
    compiler=shutil.which("g++")
    if not compiler:
        pytest.skip("C++17 compiler unavailable")
    repo=pathlib.Path(__file__).resolve().parents[1]
    executable=tmp_path/"credit_page_host"
    subprocess.run([compiler,"-std=c++17","-O2","-Wall","-Wextra","-Werror","-pthread",
                    "-I"+str(repo/"cuda"),str(repo/"tests/credit_page_retirement_host.cpp"),
                    "-o",str(executable)],check=True)
    result=subprocess.run([str(executable)],check=True,capture_output=True,text=True)
    assert "directed owner controls=27648" in result.stdout
    assert "cycle states=1000" in result.stdout
