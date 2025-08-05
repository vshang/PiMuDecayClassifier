predictor.so: main.obj
	cl.exe /LD /Fepredictor /openmp main.obj language
main.obj: main.c
	cl.exe /c /openmp /Ox main.c language
