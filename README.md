# MatrixFFN
 a feed forward network with sigmoid activation function - allows 'n' hidden layers

The base of this library are its matrix classes, and each of them can be used alone as a mathematical library:

- **'Matrix'** on the CPU,
- **'MatrixILGPU'** with ILGPU ( graphics card with CUDA or OpenCL, or the CPU accelerator ),
- **'MatrixDX'** with DirectX 12 ( every graphics card under Windows, or WARP, the software device of Windows ).

They have the same functions in the same three ways ( on the matrix itself, static with a returned new matrix, static into a given target for the best speed ) and give the same results, bit for bit; only the sigmoid of 'MatrixDX' differs from `Math.Exp` by at most 3 units in the last place, and `MS_Sum` of 'MatrixILGPU' adds in no fixed order, so its last digits can differ ( appendix ). The networks **'FFN'**, **'FFN_ILGPU'** and **'FFN_DX'** are examples of use built on them, one per matrix class. The matrix classes and their helpers are listed in chapter 5, the toolbox.

**MatrixFFN is a use case for 'Matrix' and for C#.** 'Matrix' and 'FFN' are the originals, the model for everything else. Every other class is a variant that stays as close to its model as possible:

- 'MatrixILGPU' and 'MatrixDX' have the functions of 'Matrix' with the same names, in the same three ways and with the same checks,
- 'FFN_ILGPU' and 'FFN_DX' follow 'FFN' function by function; added is only what the device needs: the device itself, the synchronization of CPU-side and GPU-side and `Dispose( )`,
- each network has its own window class: 'FFN_Window' for 'FFN', 'FFN_ILGPU_Window' for 'FFN_ILGPU' and 'FFN_DX_Window' for 'FFN_DX'. Every window owns its own network, and the two variants follow the 'FFN_Window' line by line.

So the network shows what the matrix classes are for, and the variants show how the same C# code moves from the CPU to ILGPU and to DirectX 12. Read 'FFN' first, then put a variant next to it: what differs is what the device needs. How close the variants are to their model is measured in the appendix ( "The variants against their model" ).

## <u>1.About this namespace</u>

Purpose of this class library is **'FFN'** a feed forward network implementation. 

The class makes **n** hidden layers possible - it is your choice. For convenience networks can be loaded and saved. This feature is quite practical as there is the **'FFN_Window'** giving you an **UI** to define and train networks. Trained networks can then be used in every program using the **'FFN'** internally - this gives everything into your hands to your success.

You can use Excel files for your datasets. With **DbaseFrame** your datasets can be buffered in quite easily. The **'FFN_Window'** is only using that option for data loading. But you still can use raw data directly for the **'FFN'**-class.

The network is optimized as good as I could by using global fields as much as possible to avoid the garbage collector. The GC is one of the best inventions for C# but it will use memory and after a while CPU-resources in the background thus slowing calculations down.

Input and output layers use normal **double[]** giving only a low threshold for the common programmer to move data in all convenience. On that base a dataset is a field of arrays - a ragged array ( **double\[]\[]**  ). 

I would prefer to use the Excel sources and that's why the **'FFN_Window'** is using it. You can see a built-in example with a parabola and for the loading the same dataset as Excel-version. The columns are marked as input/output telling the class their meaning. You can give this information manually for datasets having no headers. Creating datasets in Excel-version can be done with the <u>DbaseFrame</u> - look at the repository on GitHub "https://github.com/MarcTolkmitt/DbaseFrame".

**Update 19.12.2026 ( package 1.7.3 ):** all three networks ( 'FFN', 'FFN_ILGPU', 'FFN_DX' ) learn and predict in two ways:

| | one pattern at a time | a block of patterns |
|-|-|-|
| learning | `Fit` ( live learning ) | `FitBlock( inputs, outputs, epochs, block )` ( batch learning; `block = 1` is live learning ) |
| predicting | `Predict` | `PredictBlock( inputs, window )` |

`FitBlock` presents every pattern once per epoch in random order like `Fit`, but changes the weights once per block with the mean of the block; the bias is multiplied with the mean of its gradient. With `block = 1` it calculates exactly like `Fit` / `Train`. A block makes one learning step, so it needs about `block` times more epochs for the same result; for that it runs much faster on a graphics card. Which block size fits which network and device is measured in the appendix.

```c#
    using FFN_ILGPU net = new( new[ ] { 2, 40, 20, 10, 1 }, true, "net.network" );
    net.FitBlock( inputs, outputs, 1000, 1024 );                 // batch learning in blocks of 1024 patterns
    double[ ][ ] results = net.PredictBlock( inputs );           // all inputs at once
```

**Update 19.12.2026 ( package 1.7.4 ):** 'FFN_ILGPU' and 'FFN_DX' learn in blocks up to 1.6 times faster: the learning rates are uploaded once per network instead of once per block, and the bias is not downloaded again when its CPU-side is current. The results are the same as before ( measured in the appendix, "Learning in blocks faster" ).

![TrainBlock speed, network 2-40-20-10-1](https://raw.githubusercontent.com/MarcTolkmitt/MatrixFFN/master/images/trainblock-2-40-20-10-1.png)

**Update 27.12.2026 ( package 1.14.3 ):** the sigmoid of all three matrix classes and all three networks has a temperature T: 1 / ( 1 + e^( -x / T ) ). The default T = 1 is the sigmoid as before, a network without T calculates bit for bit like before. T is a normal parameter ( `new FFN( layers, true, "net.network", 0.5 )` ) and a field in the three windows; it is saved with the network. What T does and which T learned best is measured in chapter 6.

## <u>2.the twin of **'FFN'** is **'FFN_ILGPU'**</u>

Having found **ILGPU** for C# led to the twin of **'FFN'**. **ILGPU** is giving you the ability to use the **GPU** for your own needs and me the possibility to offer the **'FFN'** as **'FFN_ILGPU'**.

Using **'Matrix'** in the maths of the network made the transpilation elegant to **'Matrix_ILGPU'** on the other hand. I only had to rewrite my C# work into 3 new parts:

1. define an **'Action'**: the parameters for the kernel and then the working kernel's name
2. instantiate the **'Action'** in the constructor
3. put the original codework into a kernel having a position in the problem field ( like with **ParallelFor** ).
4. calling this kernel via the **'Action'** in the original function.

Quite complex at the beginning to add 3 new parts to the original code - but having its own beauty. Watching the kernels in their reduction as they have a position in the problem field is awesome.

Example: the original function 

```c#
    public Matrix DeriveSigmoid(double temperature = 1.0)
    {
        Matrix temp = new(sizeX, sizeY, 0);
        for (int posX = 0; posX < sizeX; posX++)
            for (int posY = 0; posY < sizeY; posY++)
                temp.data[posX, posY] =
                    data[posX, posY] *
                    (1 - data[posX, posY]) / temperature;

        return (temp);

    }   // end: DeriveSigmoid
```

will lead to an 'Action' being evoked using the kernel

```c#
    public MatrixILGPU DeriveSigmoid( double temperature = 1.0 )
    {
        CheckDisposed( this );
        MatrixILGPU target = new( accelerator, sizeX, sizeY, 0);

        actionDeriveSigmoid_any(
            dataIl.Extent.ToIntIndex(),
            dataIl,
            target.dataIl,
            temperature );

        target.data = target.dataIl.GetAsArray2D();

        return ( target );

    }   // end: DeriveSigmoid

    public static void DeriveSigmoid_any_Kernel(
            Index2D index,
            ArrayView2D<double, Stride2D.DenseX> source,
            ArrayView2D<double, Stride2D.DenseX> target,
            double temperature
        )
    {
        target[ index.X, index.Y ] =
                    source[ index.X, index.Y ] *
                    ( 1 - source[ index.X, index.Y ] ) / temperature;

    }   // end: DeriveSigmoid_instance_Kernel
```

Here you can see the code's beauty. Originally there is a loop used for a position that is not there for the kernel as it is in position as part of the threadgroup running the kernel on the GPU. These positional reductions are the power for the kernels fulfilling matrix calculations for the **'Matrix_ILGPU'**-class.

**Update 27.12.2026 ( package 1.14.3 ):** the examples show today's code: the derivative has the temperature T ( chapter 6 ), and the ILGPU function checks first that the matrix is not disposed and creates its result on the accelerator of its input. A value like T is given to the kernel as one more parameter, like the matrices.

**Update 17.12.2026 ( package 1.5.0 ):** the classes of the calculation, 'Matrix' and 'MatrixILGPU' with their new small twins for single values, are listed in chapter 5, the toolbox.

**Update 17.12.2026 ( package 1.5.3 ):** **'FFN_ILGPU'** is `IDisposable`: `Dispose( )` frees the GPU memory of all its matrices and of the local data. `Predict`, `Train`, `LoadData`, `InitLocalData` and `DataNetInit` free the matrices they replace themselves, so a long training does not collect GPU memory any more ( measured in the appendix ). The ILGPU context is now created with `EnableAlgorithms( )`: without it a NVIDIA graphics card ( CUDA ) can not build the kernels that use `Math.Exp` ( sigmoid ), the network stopped already when creating the first matrix.

### <u>3.Demo program</u>

There is a demo program for the whole project. 

**Update 16.12.2026 ( package 1.4.6 ):** the package itself is now the demo program ( `MatrixFFN.exe` ). Its main window has menus to show the parabola and the ILGPU devices and a small menu for **'FFN'**. The menu item "Open the FFN window" opens the **'FFN_Window'**, the menu item "Open the FFN_ILGPU window" opens the **'FFN_ILGPU_Window'** - a copy of the **'FFN_Window'** that is kept in step with it and uses **'FFN_ILGPU'** as network ( own network file `FFN_ILGPU.network` ). How the tests went is written down in the appendix at the end.

**Update 17.12.2026 ( package 1.5.7 ):** the menu "Data / ILGPU device" chooses the device of the ILGPU classes ( "Auto": the first GPU that can calculate in `double`, else the CPU; "GPU"; "CPU" ). Choose it before opening the FFN_ILGPU window; afterwards it is locked and shows the device in use. "Show the ILGPU devices" tells which devices can not calculate in `double` and which `gpuNumber` each usable GPU has.

**Update 17.12.2026 ( package 1.5.8 ):** the menu "Data / ILGPU device" is gone again. Instead the menu **'FFN'** has three items "Open an FFN_ILGPU window ( Auto / GPU / CPU )": every click opens a new **'FFN_ILGPU_Window'** with its own network on the chosen device, so one simulation can run on the CPU and another one on the GPU at the same time. The title shows the network file ( `FFN_ILGPU_<device>_<number>.network`, the lowest number that no open window uses ) and the device. Closing a window with X ends it for real: the automatic training stops, and the network frees its GPU memory after the running work.

"Open the FFN window" works the same way: every click opens a new **'FFN_Window'** with its own network, so several of them can learn side by side. The first one uses `FFN.network`, the next ones `FFN_2.network`, `FFN_3.network` and so on ( the lowest number that no open window uses ), and the title shows the file. In the demo X ends such a window for real; used in your own program, an 'FFN_Window' still only hides on X until `isNowToEnd` is set ( appendix, "Several 'FFN_Window'" ).

**Update 19.12.2026 ( package 1.7.4 ):** the three network windows have a field "block size ( 1 = Fit )" under the training buttons. With 1 they learn with `Fit` like before, with a larger number with `FitBlock` in blocks of that size ( "train" and the automatic training ). The field starts with the block size measured as fastest for the network: 64 in the 'FFN_Window', 1024 in the 'FFN_ILGPU_Window', 4096 in the 'FFN_DX_Window' ( appendix, "Learning in blocks faster" ). Remember that a block is one learning step: for the same result it needs more epochs.

**Update 20.12.2026 ( package 1.8.1 ):** the field is now a list that can also be typed into: 1, 8, 16, 32 and the fastest block size of the network ( 64, 1024 or 4096 ). It starts with **1** ( `Fit` ): the demo data has only 21 patterns, a larger block makes fewer learning steps per epoch, and the demo would show nearly nothing learned ( appendix, "The block size list in the windows" ). The tooltip names the fastest size. Opening a network window does not take the focus any more: its three zoom windows were shown once when created and became the active window for a moment.

**Update 20.12.2026 ( package 1.8.2 ):** the right mouse button on the value chart of the 'FFN_Window' chooses how the network is shown: the curve like before, target to prediction, a slice, a heat map or a 3D surface over two inputs, a matrix of all input pairs, parallel coordinates. In the zoom window sliders set the inputs that are not on an axle. So a network with more than one input can be looked at as a whole ( appendix, "The views of the value chart" ). The other two windows follow later.

**Update 27.12.2026 ( package 1.14.3 ):** the three network windows have a field "temperature T ( 1 = classic )" above "initialize network". It starts with 1; its list offers 1, 0.5, 0.4 and 0.6, the tooltip names the measured best value 0.5 ( chapter 6 ). T is used when "initialize network" creates the network, and it is saved with it; after loading a network the field shows its T. "0,5" and "0.5" are both read, an invalid input keeps the last valid number. The field is locked together with "initialize network".

**Update 27.12.2026 ( package 1.14.5 ):** the demo program can be installed without building it: the MSI is attached to the **[latest release](https://github.com/MarcTolkmitt/MatrixFFN/releases/latest)** of the repository ( `MatrixFFN-1.14.5.msi` on release `v1.14.5` ). It installs `MatrixFFN.exe` with its DLLs to `C:\Program Files\MatrixFFN` for all users and adds "MatrixFFN" to the start menu; a newer MSI replaces an older one. It needs the runtimes .NET 11 and Windows Desktop 11, they are not included. The MSI is signed with the author's own certificate, not with one of a public authority, so Windows names the publisher as unknown. The library for your own programs stays the NuGet package.

### <u>4. FFN_DX</u>

**Update 18.12.2026 ( package 1.6.2 ):** the first step is done: **'MatrixDX'**, the twin of 'Matrix' on DirectX 12 ( compute shaders of Direct3D 12 ). 'FFN_DX' itself is not written yet.

Why DirectX: every graphics card under Windows comes with a Direct3D 12 driver, no CUDA or OpenCL is needed. A computer without a graphics card that can calculate in `double` uses WARP, the software device of Windows, so the same code runs everywhere.

'MatrixDX' is built like 'Matrix' and takes over what was learned with 'MatrixILGPU':

- the same functions in the same three ways ( on the matrix itself, static with a returned new matrix, static into a given target for the best speed ),
- the same results as 'Matrix', bit for bit ( measured on WARP, appendix ). Only the sigmoid uses an own `ExpDouble`, because the shader language HLSL has no `exp` for `double`: it differs from `Math.Exp` by at most 3 units in the last place,
- `data` is the CPU-side; the kernels are recorded and run when the CPU-side is needed ( `SynchronizeCPU( )`, `ToArray`, `MS_Sum`, saving ), like 'MatrixILGPU' since package 1.5.9,
- one shared device per program, `MatrixDX.deviceChoice` chooses it ( `DeviceChoice_DX` ), `Dispose( )` frees the GPU-side.

**Update 18.12.2026 ( package 1.6.3 ):** 'MatrixDX' can be used alone as a mathematical DLL, without 'FFN_DX': a 'MatrixDX' that is dropped without `Dispose( )` is freed by the garbage collector ( finalizer, like the buffers of ILGPU ), `Multiply` has no size limit of its own any more, several threads may calculate at the same time ( appendix ).

**Update 18.12.2026 ( package 1.6.4 ):** **'FFN_DX'** is written: the twin of 'FFN_ILGPU' on 'MatrixDX', line by line with the same functions, and **'DataNetDX'** for its normalization. A network file of 'FFN_DX' is the same as one of 'FFN' and 'FFN_ILGPU', each can load the networks of the others. The weights stay bit-identical to 'FFN'; because of the sigmoid ( `ExpDouble` ) `Predict` differs by about one unit in the last place, and over many epochs the weights by that much, too ( appendix ). 'FFN_DX' has no window yet.

**Update 18.12.2026 ( package 1.6.5 ):** **'FFN_DX_Window'**, the twin of 'FFN_ILGPU_Window', with three menu items in the demo: "Open an FFN_DX window" with "Auto" ( the first graphics card that can calculate in `double`, else WARP ), "graphics card" and "WARP". Like the ILGPU windows, every window has its own network on its own device, several can run at the same time, X ends the window and frees its network ( appendix ).

```c#
    using FFN_DX net = new( new[ ] { 2, 4, 1 }, true, "dx.network" );   // device: 'MatrixDX.deviceChoice'
    net.Fit( inputs, outputs, 100 );
    double[ ] result = net.Predict( new double[ ] { 3, 3 } );
    // one network on a chosen device: new FFN_DX( layers, true, "warp.network", new DeviceChoice_DX( DeviceKind.CPU ) )
```

The kernels are in `Tools/MatrixDX.hlsl`. Building the package from its source needs `dxc.exe` of the Windows SDK 10.0.26100 ( else set the property `DxcPath` ), it compiles them to DXIL and puts them into the DLL. Using the package does not need the SDK.

**Update 27.12.2026 ( package 1.14.4 ):** building takes the highest installed Windows SDK that has an `x64\dxc.exe` under `Windows Kits\10\bin`, no fixed SDK version any more; the property `DxcPath` still comes first. The kernels of SDK 10.0.28000 calculate like those of 10.0.26100: the same 420 values of 'MatrixDX' and the same 195 lines of 'FFN_DX' on a NVIDIA RTX 5060 Ti and on WARP, although the DXIL files are not byte-equal.

```c#
    MatrixDX.deviceChoice = new DeviceChoice_DX( DeviceKind.CPU );    // WARP, optional; default 'Auto'
    using MatrixDX m = new( 3, 2, 1.5 );        // GPU-side is created with the matrix
    m.AddScalar( 1 );                           // recorded for the GPU
    double error = m.MS_Sum( );                 // runs the recorded kernels, sum on the GPU, root on the CPU
    m.SynchronizeCPU( );                        // only now 'data' holds the result of 'AddScalar'
```

### <u>5. die Toolbox: Matrix und mehr</u>

All of them are in the folder `Tools` and in the namespace `MatrixFFN.Tools`. They are made for the networks, but every class can be used on its own.

#### <u>5.1 The calculation</u>

| File | Class | What it does |
|-|-|-|
| `Matrix.cs` | 'Matrix' 1.5.0 | the matrix calculations of 'FFN' on the CPU: add, subtract, multiply ( Falk-scheme ), transpose, sigmoid and its derivative, `MS_Sum` for the error, conversion from and to arrays, saving and loading. Most functions come in three ways: on the matrix itself, static with a returned new matrix, static into a given target ( best speed ). **Update 26.12.2026 ( 1.5.0 ):** `ToSigmoid` and `DeriveSigmoid` have a temperature T ( `double temperature = 1.0` ) in all three ways ( chapter 6 ) |
| `MatrixILGPU.cs` | 'MatrixILGPU' 1.7.0 | the twin of 'Matrix' for 'FFN_ILGPU': the same functions as kernels on the accelerator ( chapter 2 ). `data` is the CPU-side, the GPU-side is synchronized with `SynchronizeCPU( )` / `SynchronizeGPU( )`. All instances share one ILGPU context ( with `EnableAlgorithms( )`, needed for CUDA ) and one accelerator per device; `MatrixILGPU.deviceChoice` chooses the default device, `MatrixILGPU.deviceName` shows it. **Update 17.12.2026 ( 1.3.4 ):** `MatrixILGPU.GetAccelerator( choice )` gives the accelerator of any device ( created once per device ), every constructor has a variant with that accelerator as first parameter, a result lies on the accelerator of its inputs. Matrices of different devices can not be calculated together ( `InvalidOperationException` ). **Update 17.12.2026 ( 1.3.5 ):** the functions do not wait for their kernel any more ( no `accelerator.Synchronize( )` after each kernel ), as the class always said: the CPU-side is synchronized by hand with `SynchronizeCPU( )`, which waits for the kernels before it. **Update 26.12.2026 ( 1.7.0 ):** the same temperature, given to the kernels as a value |
| `DeviceChoice_ILGPU.cs` | 'DeviceChoice_ILGPU' 0.2.0 | the choice of a device: `Auto` ( first GPU that can calculate in `double`, else the CPU ), `GPU` ( with `gpuNumber` among these GPUs, CUDA before OpenCL ) or `CPU`. As default for all ILGPU objects set it before the first one, e.g. `MatrixILGPU.deviceChoice = new DeviceChoice_ILGPU( DeviceKind.CPU );`; for one network give it to the constructor: `new FFN_ILGPU( layers, true, "cpu.network", new DeviceChoice_ILGPU( DeviceKind.CPU ) )` |
| `Double_ILGPU.cs` | 'Double_ILGPU' 0.2.0 | one `double` with CPU-side `value` and GPU-side. A kernel can give back a result only into memory on the GPU; `MS_Sum` adds up into it with `Atomic.Add`. It can lie on a given accelerator |
| `Integer_ILGPU.cs` | 'Integer_ILGPU' 0.2.0 | the same for one `int`, e.g. for counters |
| `String_ILGPU.cs` | 'String_ILGPU' 0.2.0 | a text as UTF-8 bytes on the GPU, the memory grows with a longer text. A base for searching in texts with a kernel; `CharIndex( byteIndex )` gives the character position of a byte position |
| `MatrixDX.cs` | 'MatrixDX' 0.3.0 | the twin of 'Matrix' on DirectX 12 ( chapter 4 ): the same functions in the same three ways, bit for bit like 'Matrix' ( sigmoid: at most 3 units in the last place ). `IDisposable`, synchronized like 'MatrixILGPU'. **Update 26.12.2026 ( 0.3.0 ):** the same temperature |
| `MatrixDX.hlsl` | 0.2.0 | the 11 kernels of 'MatrixDX' in HLSL, compiled to DXIL while building and put into the DLL; the sigmoid kernels divide by T |
| `AcceleratorDX.cs` | 'AcceleratorDX' 0.1.1 | the Direct3D 12 device of 'MatrixDX': buffers, one recorded command list, run and wait; `AcceleratorDX.Adapters( )` lists the graphics cards ( with or without `double` ) and WARP |
| `DeviceChoice_DX.cs` | 'DeviceChoice_DX' 0.1 | the choice of the device for 'MatrixDX': `Auto` ( first graphics card with `double`, else WARP ), `GPU` ( with `gpuNumber` ) or `CPU` ( WARP ) |

The four ILGPU classes are `IDisposable` ( since 1.5.0 ): `Dispose( )` frees the GPU-side, the CPU-side ( `data` resp. `value` ) stays usable. Using the GPU-side afterwards throws an `ObjectDisposedException`. The shared context and accelerator stay for the other instances.

```c#
    using MatrixILGPU m = new( 3, 2, 1.5 );     // GPU-side is created with the matrix
    m.AddScalar( 1 );                           // kernel on the GPU
    double error = m.MS_Sum( );                 // sum on the GPU into a 'Double_ILGPU', root on the CPU
    m.SynchronizeCPU( );                        // only now 'data' holds the result of 'AddScalar'
```

#### <u>5.2 The data</u>

| File | Class | What it does |
|-|-|-|
| `Pattern.cs` | 'Pattern' 1.1.0 | normalizes one feature onto [ 0.25, 0.75 ] inside the sigmoid range and back, so the network can still correct errors at the edges |
| `DataNet.cs` | 'DataNet' 1.3.0 | one 'Pattern' per feature of the input resp. output layer: normalizes whole datasets for 'FFN' forwards and back, saved with the network |
| `DataNetILGPU.cs` | 'DataNetILGPU' 1.5.0 | the same for 'FFN_ILGPU'; keeps the matrix of its last `DataNetInit` and frees it with `Dispose( )` |
| `DataNetDX.cs` | 'DataNetDX' 0.2.0 | the same for 'FFN_DX', with a 'MatrixDX' |

#### <u>5.3 The display and helpers</u>

| File | Class | What it does |
|-|-|-|
| `CanvasChart.cs` | 'CanvasChart' 1.2.0 | up to two lines of data, scaled into a given 'Canvas'; points can stay unconnected, the view can be cut to the last values |
| `CanvasChartViews.cs` | 'CanvasChart' ( part ) 0.1 | the views for more inputs, chosen with the right mouse button: target to prediction, slice, heat map, 3D surface, matrix of input pairs, parallel coordinates ( appendix, "The views of the value chart" ) |
| `CanvasTopic.cs` | 'CanvasTopic' 1.2.0 | draws the structure of the network ( layers and connections ) into a given 'Canvas' |
| `CanvasWindow.xaml` | 'CanvasWindow' 1.2.0 | a bigger window for both diagrams |
| `StopWatch.cs` | 'StopWatch' 1.1.0 | wrapper of 'Stopwatch' with formatted output |
| `Message.cs` | 'Message' 0.3.0 | short way to a 'MessageBox', without an instance; an optional owner window is locked while the message is open |





### <u>6. The temperature of the sigmoid</u>

The sigmoid of MatrixFFN can have a temperature T. T divides the input of a node before the sigmoid calculates:

```
    s = 1 / ( 1 + e^( -x / T ) )            the output of a node
    s * ( 1 - s ) / T                       its derivative, used for learning
```

**T = 1 is the sigmoid as it always was, and it stays the default.** Nothing changes for a program that does not give a T. The value that learned best in the measurements below is **T = 0.5**; it is offered where T is chosen ( the list in the windows ), not as default. A network that is prepared with care may be used as a tool for years, so the time for trying a temperature can be well spent.

```c#
    FFN net = new( new[ ] { 2, 40, 20, 1 }, true, "net.network", 0.5 );          // T = 0.5
    using FFN_ILGPU gpu = new( new[ ] { 2, 40, 20, 1 }, true, "gpu.network", null, 0.5 );   // device first, then T
    double t = net.temperature;                   // saved with the network; old files load with T = 1
```

#### <u>6.1 What T does to the sigmoid</u>

| x ( input of the node ) | -4 | -2 | -1 | 0 | 1 | 2 | 4 |
|-|-|-|-|-|-|-|-|
| T = 0.25 | 0.0000 | 0.0003 | 0.0180 | 0.5 | 0.9820 | 0.9997 | 1.0000 |
| T = 0.5 | 0.0003 | 0.0180 | 0.1192 | 0.5 | 0.8808 | 0.9820 | 0.9997 |
| **T = 1 ( default )** | 0.0180 | 0.1192 | 0.2689 | 0.5 | 0.7311 | 0.8808 | 0.9820 |
| T = 2 | 0.1192 | 0.2689 | 0.3775 | 0.5 | 0.6225 | 0.7311 | 0.8808 |

A smaller T makes the curve steeper: with T = 0.5 a node reaches 0.98 already at x = 2, with T = 1 only at x = 4. A larger T makes it flatter. All curves go through 0.5 at x = 0 and stay between 0 and 1: T does not change the range of the outputs, only how fast a node switches.

#### <u>6.2 What T does to learning</u>

| x | -4 | -2 | -1 | 0 | 1 | 2 | 4 |
|-|-|-|-|-|-|-|-|
| T = 0.25 | 0.0000 | 0.0013 | 0.0707 | 1.0 | 0.0707 | 0.0013 | 0.0000 |
| T = 0.5 | 0.0007 | 0.0353 | 0.2100 | 0.5 | 0.2100 | 0.0353 | 0.0007 |
| **T = 1 ( default )** | 0.0177 | 0.1050 | 0.1966 | 0.25 | 0.1966 | 0.1050 | 0.0177 |
| T = 2 | 0.0525 | 0.0983 | 0.1175 | 0.125 | 0.1175 | 0.0983 | 0.0525 |

The error goes back into the weights over the derivative. With T = 1 it is at most 0.25; with T = 0.5 it is twice as high in the middle ( 0.5 ), but falls faster to the sides. A node with a small T learns strongly while its input is near 0 and hardly at all when it is far out in the saturation. With T = 0.25 the peak is 1.0, but very narrow: that is why too small a temperature spoils large networks, many nodes run into the saturation and stop learning.

#### <u>6.3 How it was measured</u>

- 62 learning tasks: chain equations of x¹ to x⁵ ( 31 combinations, the data of the appendix "Chain equations" ), each with two ratings,
- three network forms: 2-40-20-1, 2-40-40-40-1, 2-80-40-20-1,
- for every task 16 networks with a random start, together 992 networks per point,
- T = 0.25 / 0.4 / 0.5 / 0.6 / 0.75 / 1 / 2, everything else the same,
- the automatic training like in the window, 9000 and 20000 generations,
- measure: the error at the end, the median over the 992 networks, and how many of them come under 0.27.

Measured from 20.12.2026 to 25.12.2026 on a NVIDIA RTX 5060 Ti with a measuring copy of 'Matrix' that had a temperature field; T = 1 was the package itself. The temperature in the package ( 1.14.3 ) calculates at the same place and is bit for bit like the formula ( appendix, "The temperature of the sigmoid" ).

#### <u>6.4 The error at the end</u>

Median of the error after 9000 generations ( smaller is better ):

| T | 0.25 | 0.4 | 0.5 | 0.6 | 0.75 | **1** | 2 |
|-|-|-|-|-|-|-|-|
| 2-40-20-1 | 0.057 | 0.046 | 0.048 | 0.063 | 0.109 | **0.249** | 0.591 |
| 2-40-40-40-1 | 0.065 | 0.029 | 0.025 | 0.026 | 0.045 | **0.152** | 0.476 |
| 2-80-40-20-1 | 0.278 | 0.032 | 0.023 | 0.021 | 0.023 | **0.044** | 0.334 |

Between T = 0.4 and 0.6 there is a wide valley for all three networks. The network 2-40-20-1 gets 0.048 at T = 0.5 against 0.249 at T = 1: a fifth of the error. Inside the valley the values differ by about 0.01 at most, so a value around 0.5 fits all three forms. Too cold harms the wide network ( 0.278 at T = 0.25 ), too warm ( T = 2 ) is worse than T = 1 for all three.

Networks under an error of 0.27 ( of 992 ):

| T | 0.25 | 0.5 | **1** | 2 |
|-|-|-|-|-|
| 2-40-20-1 | 957 | 983 | **487** | 189 |
| 2-40-40-40-1 | 918 | 986 | **634** | 367 |
| 2-80-40-20-1 | 468 | 985 | **934** | 487 |

With T = 1 about every second network 2-40-20-1 gets there, with T = 0.5 nearly all. At T = 0.5 the three forms are equal ( 983, 986, 985 ), the choice of the form matters less. It is not an average of a few tasks: at T = 0.5 the network 2-40-20-1 is better than at T = 1 in all 62 tasks ( 2-40-40-40-1 in 61, 2-80-40-20-1 in 52 ).

#### <u>6.5 Learning longer does not replace the temperature</u>

| network | T = 1, 9000 | T = 1, 20000 | T = 0.5, 9000 | T = 0.5, 20000 |
|-|-|-|-|-|
| 2-40-20-1 | 0.249 | 0.147 | 0.048 | 0.036 |
| 2-40-40-40-1 | 0.152 | 0.106 | 0.025 | 0.018 |
| 2-80-40-20-1 | 0.044 | 0.029 | 0.023 | 0.018 |

T = 0.5 after 9000 generations is better than T = 1 after 20000 for all three networks. So the temperature does not only make learning faster: without it the network does not get there in twice the time.

#### <u>6.6 Counter-check: is it the learning rate?</u>

T = 0.5 doubles the derivative in the middle, which looks like a doubled learning rate. So the same measurement ran with T = 1 and a learning rate two and four times as large:

| network | T = 1 | T = 1, rate × 2 | T = 1, rate × 4 | T = 0.5 |
|-|-|-|-|-|
| 2-40-20-1 | 0.249 | 0.277 | 0.267 | 0.048 |
| 2-40-40-40-1 | 0.152 | 0.118 | 0.135 | 0.025 |
| 2-80-40-20-1 | 0.044 | 0.045 | 0.041 | 0.023 |

With a larger learning rate the error stays where it was; about as many tasks get better as worse, that is scatter. The steeper curve brings the gain, not a larger step. Limit: the automatic training adjusts the learning rate itself; a fixed doubled rate without it was not measured.

#### <u>6.7 Limit: many layers</u>

A first measurement used as many hidden layers of 21 nodes as the task has terms. Networks under an error of 0.05 ( of 16 ):

| task ( hidden layers ) | x1 ( 1 ) | x2 ( 2 ) | x1+x2 ( 3 ) | x3 ( 3 ) | x1+x3 ( 4 ) | x4 ( 4 ) | x1+x4 ( 5 ) | x2+x3 ( 5 ) | x5 ( 5 ) | 6 and more |
|-|-|-|-|-|-|-|-|-|-|-|
| T = 0.25 | 16 | 16 | 13 | 14 | 10 | 0 | 1 | 0 | 0 | 0 |
| T = 0.5 | 15 | 16 | 14 | 10 | 9 | 12 | 4 | 6 | 4 | 0 |
| **T = 1** | 16 | 9 | 3 | 0 | 12 | 6 | 1 | 11 | 4 | 0 |
| T = 2 | 16 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |

Up to 5 layers T = 0.5 helps mostly ( together 90 networks learned instead of 62 ). T = 0.25 helps flat networks and fails from 4 layers on, as the narrow derivative of 6.2 says. From 6 layers on no network learned with any temperature: that limit is the depth, not the steepness. ( 20./21.12.2026, one rating, at most 100,000 epochs; "6 and more" are 22 tasks, all 0 of 16. )

#### <u>6.8 What was not measured</u>

Other data than the chain equations, learning by hand in the window ( only the automatic training ), the Intel Arc. The values hold for these networks and tasks; for an own problem try 1 and 0.5 and compare.

### <u>7.Donations</u>

You can if you want donate to me for the **GitHub content**. I always can use it, thank you.

https://www.paypal.com/ncp/payment/LN9JZTFMZS3NW

### <u>Appendix: tests and test history</u>

State: package 1.5.15, demo `MainWindow` 0.3.1, classes `FFN` 1.4.2, `FFN_ILGPU` 1.4.4, `FFN_Window` 1.3.2, `FFN_ILGPU_Window` 0.3.4, `Message` 0.2.0, `Matrix` 1.2.5, `MatrixILGPU` 1.3.5, `DataNetILGPU` 1.3.1, `DeviceChoice_ILGPU` 0.1, `Double_ILGPU`, `Integer_ILGPU`, `String_ILGPU` 0.1.4. All tests below were run between 15.12.2026 and 17.12.2026 as console programs against the built DLL. The windows were created but never shown, the buttons were called like a click. **Update 17.12.2026 ( package 1.5.14 ):** one test clicks the shown windows with UI automation ( table "Messages belong to their network window" ). Every finding was measured before and after its correction, and every test has a counter-check that has to show a difference.

**Measuring environment:** Intel Core 5 120U, 16 GB, Windows 11, .NET 11. The graphics of this computer can not calculate in `double`, so the ILGPU classes were measured on the ILGPU CPU accelerator ( a copy with `GetPreferredDevice( true )` instead of `false` ). The library itself is unchanged and still prefers the GPU. **Update 17.12.2026 ( package 1.5.6 ):** since `DeviceChoice_ILGPU` the library itself falls back to the CPU accelerator on such a computer.

#### Regression: does 'FFN_ILGPU' calculate like 'FFN'?

| Test | Why | Result |
|-|-|-|
| one start network, loaded by both, then 200 epochs `Train` in a fixed order ( 2-4-1 and 2-10-8-1 ) | 'FFN' is the reference, 'FFN_ILGPU' is its twin | bit-identical: error per pattern, error sums, `Predict` of all 21 points, weights, learning rates |
| network saved by 'FFN_ILGPU', loaded by 'FFN' | same file format for both | same prediction |
| `Predict_LocalData`, `ToString`, `Print`, `ArrayToString` ( new in 'FFN_ILGPU' 1.3.1, copied from 'FFN' ) | the twin should offer the same functions | same values and texts as 'FFN', same exceptions for a wrong index and a wrong input width |
| counter-check: 'FFN_ILGPU' trains one pattern more | the comparison must see a difference | difference of the prediction 2.5e-3 ( 2-4-1 ) and 0.2 ( 2-10-8-1 ) |

#### Correct learning ( found and corrected )

| Finding | Measured before | After the correction |
|-|-|-|
| `Fit` / `Fit_LocalData` trained only half of the patterns per epoch ( loop up to `drawPool.Count` while removing from it ) | 11 of 21 calls of `Train` per epoch | 21 of 21 |
| `Train_LocalData` never set the input layer | weights of the first layer changed by exactly 0 | they learn ( change 0.07 - 0.24 ) |
| 'FFN_ILGPU': data check with `!=` instead of `==` | `Fit`, `Fit_LocalData`, `DataNetInit` threw on fitting data | they run |
| 'FFN_ILGPU.Predict' added `biasT[ pos ]` instead of `biasT[ pos + 1 ]` | other values than 'FFN' | like 'FFN' |
| 'MatrixILGPU.Multiply' added into the target instead of setting it | 2x2 ones twice into one target: 2, then 4 | 2 and 2; 'FFN_ILGPU' learns bit-identical to 'FFN' |
| 'MatrixILGPU.MS_Sum' returned always 0 | always 0 ( read in the code, not measured ) | correct sum ( measured ) |
| `SetLearningRate` threw on every network with a layer wider than 1 | `ArgumentException` "incompatible sizes" | old factor removed, new one set; `Fit` runs afterwards |
| `DataNetInit` with a constant feature | `InvalidOperationException` "Sequence contains no elements" | `ArgumentException` naming feature and layer |

#### Safety of the data

| Test | Before | After |
|-|-|-|
| save and load ( `errorMedian`, `errorSum` written as `double`, read as `Int64` ) | errorMedian 0.309 became 4.6e18 | equal |
| `learnRateTprev` and `weightsLearnrates` were not saved | `Fit` after loading threw `IndexOutOfRangeException` | saved and loaded, values bit-identical |
| saving a small network over the file of a big one | the rest of the old network stayed at the end of the file | file holds only the new network |
| process ends in the middle of saving ( 20 tries 'FFN', 10 tries 'FFN_ILGPU' ) | 20 of 20 resp. 8 of 10 files broken | all files loadable ( written to `<name>.tmp` first, then moved ) |

**Change of behaviour:** network files saved before 15.12.2026 ( 'FFN' 1.2.4 or older ) can not be loaded any more ( `EndOfStreamException` ), because the learning rates are now part of the file. Train these networks again.

#### Speed and resources of 'MatrixILGPU'

Every 'MatrixILGPU' created its own ILGPU context and accelerator. Now all instances share one ( measured on the CPU accelerator ):

| Case | Before | After |
|-|-|-|
| 100 matrices | 9,327 ms, 1,945 threads | 9 ms, 43 threads |
| 'FFN_ILGPU' 2-4-1, 1 epoch `Fit` | 31.7 s, up to 14,493 threads, 1.6 GB | 0.11 s, 43 threads, 92 MB |
| calculation | - | bit-identical |

#### The windows ( 'FFN_Window', the same code in 'FFN_ILGPU_Window' )

| Test | Before | After |
|-|-|-|
| "automatic training" | the thread was never started | runs, a second click or "stop" ends it, the aborted generation is dropped |
| buttons during "train" and "automatic training" | free; a click ended the program | locked, only "stop" is free |
| an error in the thread ( network file locked ) | end of the program resp. the window stayed locked | message in the status bar, red, buttons back |
| loading a dataset after a failed try | all buttons stayed locked | "train", "predict" free |
| empty or wrong input in the fields epochs, input #, output # | end of the program | the last valid value stays |
| "automatic training" without dataset | it ran in circles without training | does not start, like "train" |
| closing the main window during the automatic training ( 40 tries ) | - | no crash, network file loadable |
| closing the window for real ( `isNowToEnd` ) during the automatic training, the process goes on ( package 1.5.5 ) | the training went on in the background, after 123 s still running and learning | ends after the running generation ( 3.1 s 'FFN_Window', 3.6 s 'FFN_ILGPU_Window' ), the network stays unchanged afterwards |

The status bar shows the epochs of the file version and the total epochs side by side. The build has 0 warnings.

#### New in 1.5.0: numbers and texts on the GPU, 'Dispose' ( 17.12.2026 )

| Test | Why | Result |
|-|-|-|
| `MS_Sum` on the GPU ( `Atomic.Add` into a 'Double_ILGPU' ) against the sum by hand, sizes 1x1 up to 1000x1000 | before, the instance did the work on the CPU | bit-identical up to 1x3; from 1x10 on 2 - 3 different results in the last digit, because the order of the additions changes ( `Atomic.Add` ) |
| the same, then 'FFN_ILGPU' trains 200 epochs against 'FFN' | the error sum steers the learning | still bit-identical, difference 0.00E+000 |
| the field `sum` in 'MatrixILGPU' | created once, used again | `null` before the first `MS_Sum`, the same object after 1,001 calls, two matrices keep separate sums |
| 'Double_ILGPU' and 'Integer_ILGPU' to the GPU and back | the value must not change | equal for 0, -2.25, 1e-300, `double.MaxValue`, `int.MinValue`, `int.MaxValue` |
| 'String_ILGPU' to the GPU and back | UTF-8 with umlauts and characters outside the BMP | equal; a text 25,000 bytes long; half a surrogate pair becomes U+FFFD |
| 'String_ILGPU' gets a longer text | the GPU-side has to grow | new memory, the old one is freed; a shorter text keeps the memory |
| 'String_ILGPU.CharIndex' | byte position to character position | 0, 1, 2, 4, 5 for byte 0, 1, 3, 7, 8 of a text with 2- and 3-byte characters; outside it throws `ArgumentOutOfRangeException` |
| `Dispose( )` of all four classes | GPU memory is freed on request | the GPU-side is freed, a second call does nothing, the CPU-side stays, other instances and the shared accelerator keep working |
| every public method of 'MatrixILGPU' ( 49 methods, 70 cases, each matrix parameter disposed once ) | a disposed matrix must not be used | 70 of 70 throw `ObjectDisposedException`; with living matrices 0 exceptions |
| counter-check: a copy with 3 of these checks removed | the test must notice it | 12 cases fail; without the check a kernel on freed memory ended the whole process ( exception in the ILGPU thread ) or wrote into freed memory without a message |
| `LoadDataFromReader` | it allocated new GPU memory each time and kept the old one | the old memory is freed |

**Change of behaviour:** `MS_Sum( )` of 'MatrixILGPU' reads the GPU-side and does not copy it to `data` any more. If you changed the matrix on the GPU, call `SynchronizeCPU( )` before you read `data`.

#### New in 1.5.3: 'FFN_ILGPU' frees its GPU memory, 'EnableAlgorithms' ( 17.12.2026 )

Living GPU buffers counted with a counter in a test copy of 'MatrixILGPU' ( network 2-10-8-1, 21 patterns ):

| Case | 1.5.2 | 1.5.3 |
|-|-|-|
| `Fit` 1 epoch | +110 | +2 ( from 'DataNetILGPU.DataNetInit', stays ) |
| 100 x `Predict` / 100 x `Predict_LocalData` | +400 / +400 | 0 / 0 |
| 100 x `Train` | +500 | 0 |
| `Fit_LocalData` 5 epochs | +357 | -1 |
| `InitLocalData` again, while the input layer points to the old local data | +42 | +1 |
| `Train` and `Train_LocalData` alternating; local input data afterwards unchanged | +29; yes | 0; yes |
| 10 x `LoadData` | +890 | +1 |
| `Dispose( )` | - ( 3,033 buffers stayed ) | -85; a second call does nothing, `Predict` afterwards throws `ObjectDisposedException`, another network keeps working |
| window: 5 x "Init" | +220 | +12 |
| comparison 'FFN' against 'FFN_ILGPU', 200 epochs, 2-4-1 and 2-10-8-1 | bit-identical | bit-identical |
| the same with `EnableAlgorithms( )` | - | bit-identical; on the CPU accelerator the same time ( 72.9 s / 138.4 s against 81.2 s / 134.7 s, one run each ) |

`Train` and `Train_LocalData` now write `deltaWeights` into the existing matrices like 'FFN' does, instead of creating new ones.

**Change of behaviour ( package 1.5.4 ):** the early ILGPU prototype `MatIl` ( namespace `Matrix2DimILGPU` ) is no class of the package any more. Nothing in the package used it; its code stays readable as the text file `MatIl.cs.md`.

#### The device ( package 1.5.6, 17.12.2026 )

Measured on this computer ( Intel graphics without `double` ), each choice in its own process, because all ILGPU classes share one accelerator.

What `Float64` means ( 25.12.2026 ): ILGPU calls the capability to calculate with `double` "Float64", it is the same type. A graphics card with `Float64` ( the NVIDIA RTX of the measurements ) calculates the ILGPU classes in `double`, just like 'Matrix' on the CPU. An onboard graphics without `Float64` ( here the Intel graphics of a laptop, 32 bit only ) can not run the kernels of 'MatrixILGPU'; then the CPU accelerator is taken, as the table shows.

| Case | before | after |
|-|-|-|
| no choice ( default ) | `InternalCompilerException`, the ILGPU classes can not be used | CPU accelerator chosen, `Multiply` and `MS_Sum` right, 'FFN_ILGPU' learns |
| `DeviceKind.Auto`, `gpuNumber` 0 | - | like the default |
| `DeviceKind.CPU` | - | CPU accelerator |
| `DeviceKind.GPU`, `gpuNumber` 0 | - | `InvalidOperationException`: no GPU that can calculate in `double` |
| `DeviceKind.Auto`, `gpuNumber` 1 | - | the same exception |
| setting the choice after the first ILGPU object | - | `InvalidOperationException`, names the device in use |
| comparison 'FFN' against 'FFN_ILGPU' ( 2-4-1, 2-10-8-1 ) | - | bit-identical |

**Update 17.12.2026 ( package 1.5.7 ): the device in the demo menu.** The main window got the menu "Data / ILGPU device ( before the FFN_ILGPU window )" with "Auto", "GPU" and "CPU". The choice is only possible before the 'FFN_ILGPU_Window' opens the first time, because the window creates its network at once and from then on all ILGPU objects share that accelerator; afterwards the menu is locked and shows the device in use ( a new choice needs a new start of the program ). The window itself is unchanged. "Show the ILGPU devices" marks devices without `double` with "( no 'double', not used )" and lists the usable GPUs with their `gpuNumber`. Measured with the main window created but never shown, the menu items called like a click:

| Case | result |
|-|-|
| start | check mark at "Auto", menu free |
| "Show the ILGPU devices" | CPU accelerator; Intel(R) Graphics with "( no 'double', not used )"; no `gpuNumber` line, there is no usable GPU on this computer |
| "GPU" chosen | check mark at "GPU", text "ILGPU device choice: GPU, used when the FFN_ILGPU window opens" |
| opening the FFN_ILGPU window with "GPU" | "Error: ... no GPU number 0 that can calculate in 'double' ...", no window created, the menu stays free |
| then "CPU" chosen | accepted, the accelerator did not run yet |
| FFN_ILGPU window created ( not shown ) | device CPU accelerator |
| then "Auto" chosen | "Error: ... the device 'CPUAccelerator' is already in use ...", the check mark stays at "CPU" |

Not measured: the lines after `Show( )` that lock the menu and write the device into its header, because that needs the window really shown.

**Update 17.12.2026 ( package 1.5.8 ):** this menu is replaced by "Several devices" below.

#### Several devices ( package 1.5.8, 17.12.2026 )

One accelerator per device instead of one for all: every 'FFN_ILGPU_Window' gets its network on the device of its menu item. Measured with the windows really shown, but outside the screen, not activated and not in the taskbar ( the foreground window was the same before and after ):

| Case | result |
|-|-|
| `GetAccelerator` twice with "CPU" | the same accelerator; "Auto" gives it too on this computer |
| `GetAccelerator` with "GPU" | `InvalidOperationException`: no GPU that can calculate in `double` |
| `Multiply`, `AddMatrix`, `MS_Sum` with matrices on two accelerators | `InvalidOperationException` |
| calculation on the second accelerator | the result lies there, value right ( 2 ) |
| menu: "CPU" twice, "GPU", "Auto" | windows `FFN_ILGPU_CPU_1`, `FFN_ILGPU_CPU_2`; "GPU" gives "Error: ... no GPU ..." and no window; `FFN_ILGPU_Auto_1` |
| two windows in the automatic training at the same time, 6 s | both learn, epochs 2 -> 14 |
| X on the first window during the automatic training | the training ends after 1.5 s, the network frees its 32 GPU buffers, using it afterwards throws `ObjectDisposedException`, no crash |
| the second window afterwards | learns on, epochs 18 -> 32 in 3 s |
| "CPU" again | gets `FFN_ILGPU_CPU_1` again, so "Load" finds its saved network |
| closing the main window | all windows closed, their training ended, GPU buffers 106 -> 10 |
| comparison 'FFN' against 'FFN_ILGPU' ( 2-4-1, 2-10-8-1 ) | bit-identical |

**Change of behaviour:** X on an 'FFN_ILGPU_Window' does not only hide it any more; a trained network that was not saved is gone. It is saved, as before, after "train" and with "Save".

#### Synchronize by hand ( package 1.5.9, 17.12.2026 )

The 29 calls of `accelerator.Synchronize( )` directly after the kernels are removed: a kernel call only gives the order to the device, the CPU waits when it fetches the CPU-side ( `SynchronizeCPU( )`, `CopyToCPU` wait for the kernels before them ). Measured on the CPU accelerator, the old and the new version alternating:

| Case | with `Synchronize` | by hand |
|-|-|-|
| comparison 'FFN' against 'FFN_ILGPU', 200 epochs, 2-4-1 and 2-10-8-1 | bit-identical | bit-identical ( 3 runs ), cross-check and counter-check as before |
| time 2-4-1 | 81.0 / 87.0 s | 78.6 / 82.1 / 77.5 s |
| time 2-10-8-1 | 139.6 / 140.9 s | 138.0 / 130.1 / 148.6 s |
| freeing the GPU memory, several windows, closing | as in the tables above | the same, no exception |

On the CPU accelerator the times overlap, there is no measurable gain. On a graphics card it was not measured with this package; a copy from 28.11.2026 with the same change needed 11.6 instead of 46 ms per epoch there.

#### Loading from Excel checks the columns ( package 1.5.11, 17.12.2026 )

`LoadDataFromExcel` checked only that inputs and outputs fit to the network, not that the sheet really has that many columns. Now both networks throw an `ArgumentException` naming the row, if a row does not hold exactly inputs + outputs values or if there is no data row; the loaded data stay as they were. Measured with an Excel file of 21 rows with 3 values each, no header line:

| Case | before | after |
|-|-|-|
| network wants 2 + 1 = 3 columns | loaded right, first pattern ( -10; -10 ) -> 100 | the same |
| network wants 3 + 1 = 4 columns | 'FFN': `IndexOutOfRangeException`, data half overwritten; 'FFN_ILGPU': success, the output column became a third input, the output empty | `ArgumentException` "data row 1 has 3 values, the network needs 3 inputs + 1 outputs = 4" |
| network wants 1 + 1 = 2 columns | both: success, the second input column became the output, the third column was dropped without a message | `ArgumentException` "... needs 1 inputs + 1 outputs = 2" |
| Excel processes 10 s after all loads | 0 | 0 |

Edge cases, measured with the package before ( `976ad24` ) and after this check, the same result in both and in both networks:

| Case | result |
|-|-|
| header line "input, input, output", 21 rows | loaded right |
| the same file, network wants 3 inputs | the old `ArgumentException` "data has to fit to the network layers" |
| header line with 4 columns, data only in 3 | loaded, the 4th column ( second output ) is 0 in every row, no message |
| only the header line | `ArgumentException` from DbaseFrame "no data below the header line" |
| empty sheet | `ArgumentException` from DbaseFrame "the sheet holds no data" |
| an empty cell in row 5 | loaded, the cell becomes 0, no message ( DbaseFrame: only empty cells become 0 ) |
| text "abc" in cell B5 | `ArgumentException` from DbaseFrame naming the cell |

So the check for "no data rows" is only a guard: DbaseFrame stops an empty sheet earlier. Excel processes 10 s after the loads: 0. Not run: the message in the window ( a message box would take the focus ); by the code both windows catch the `ArgumentException` and show it, before a wrong column count in 'FFN' ended with an `IndexOutOfRangeException` that the window did not catch.

#### The windows after a failed load ( package 1.5.12, 17.12.2026 )

Four lines in both windows ( `FFN_Window` 1.3.1, `FFN_ILGPU_Window` 0.3.3 ). Measured in a copy whose file dialog got the file name and whose message box wrote to the console, both windows the same:

| Case | before | after |
|-|-|-|
| loading from Excel fails ( text in a cell, 4 columns, empty sheet ) | "train", automatic and "predict" stay free; "train" does nothing ( epochs 2 -> 2 ), "predict" works on the old data | all three locked, the message names the row: "data row 1 has 4 values, the network needs 2 inputs + 1 outputs = 3" |
| "parabola" after that | - | "train" and "predict" free again, "train" 2 -> 4 epochs ( this also ends the dead end after a cancelled file dialog ) |
| Excel loaded, then "parabola" | both boxes checked, "train" took the Excel data | only "parabola" checked, "train" takes the parabola |
| closing the program during "train" | the process went on invisibly: 'FFN_Window' 200000 epochs 11 s, 'FFN_ILGPU_Window' 100 epochs 37 s | the process ends after 0.3 s ( training thread `IsBackground` ) |

`SaveData` writes a `.tmp` first and replaces the file after that, so a program ended while saving keeps the old network file. Checked again with the four lines: closing during the automatic training, several windows, training with Excel data, as before.

#### GPU buffers of 'DataNetInit' ( package 1.5.13, 17.12.2026 )

`DataNetILGPU.DataNetInit` created its matrix of learning values as a local variable and returned it; 'FFN_ILGPU' used it once and nobody freed it. Every "train", `Fit` and round of the automatic training left 2 GPU buffers ( input and output side ). Now 'DataNetILGPU' ( 1.3.1 ) keeps the matrix in a field, frees it before the next `new`, if it exists, and has `Dispose( )`; 'FFN_ILGPU' ( 1.4.3 ) frees both 'DataNetILGPU' with its other matrices ( `Dispose`, `LoadData` ). Measured in a copy that counts the living buffers of 'MatrixILGPU', windows of a 2-4-1 network:

| Case | before | after |
|-|-|-|
| window trained, open | 34 | 34 ( 2 of them kept by 'DataNetILGPU' ) |
| the same window closed | 2 left | 0 |
| automatic training over many rounds | 2 more per round | stays 34 |
| program ended during the automatic training | 4 left, also after the garbage collection | 0 |
| network `Dispose`, buffers above the start | 4 | 0 |
| 'FFN' against 'FFN_ILGPU' after `DataNetInit` and 3 epochs ( 2-4-1, 2-10-8-1 ) | bit-identical | bit-identical; counter-check with other data only for 'FFN_ILGPU': 9.0e-3 |

#### Messages belong to their network window ( package 1.5.14, 17.12.2026 )

Every message box and file dialog of the two windows gets its window as owner ( `MessageBox.Show( this, … )`, `dialog.ShowDialog( this )`, `Message.Show( text, this )` ): while it is open, its network window can not be used; the main window and other network windows stay free, so a CPU and a GPU window can go on beside each other. `FFN.LoadDataFromExcel` and `FFN_ILGPU.LoadDataFromExcel` do not show their own message any more ( "Maybe because of cancel" ), the window shows one. Measured with the real windows, the real file dialog and the real message boxes, clicked by UI automation ( both windows, 2-4-1 network ); for every dialog the test checks the owner and that the network window is locked:

| Case | before | after |
|-|-|-|
| network 3-4-1, then "parabola" | 1 message, network window locked | the same |
| Excel file with 4 columns | 1 message, locked; "train" and "predict" locked afterwards | the same |
| file dialog cancelled | **2 messages one after the other**, the window free for a moment between them | **1 message** "Nothing was loaded!", locked |
| fitting Excel file | no message, "train" and "predict" free | the same |
| closing the main window | the process ends, no Excel left | the same |

Not measurable without the focus: WPF took the network window as owner also before ( the active window of the thread ); with `this` it does not depend on that any more. **Update 17.12.2026:** measured with the focus: while loading, the test brings the main window to the front. Before, the second message after a cancelled file dialog ( "Nothing was loaded!" ) belonged to the main window: the main window was locked, the network window stayed free, and the message stayed open beside the next one. With package 1.5.14 every message belonged to its network window, in both windows, also with the main window in front.

#### 'MatrixDX' ( package 1.6.1, 18.12.2026 )

Measured on WARP ( this computer has an Intel graphics without `double` ) with a test program that compares every function of 'MatrixDX' with 'Matrix', bit for bit:

| Case | result |
|-|-|
| add, subtract, multiply by a scalar and element by element, sigmoid derivative, in all three ways, sizes [1,1], [1,0], [3,0], [37,53], [1,1000], [1000,1], [300,701] | bit-identical |
| `Transpose` and `Multiply` ( 7 shapes, also an edge of 500 ), the same error messages ( with the name 'MatrixDX' ) | bit-identical |
| `ToSigmoid`, 4018 values from -40 to 40 and the borders ±700, ±800, 709.5, -708.5 | bit-identical to `ExpDouble` on the CPU; against 'Matrix' ( `Math.Exp` ) 176 values differ, by at most 3 units in the last place |
| `MS_Sum`, also right after a kernel | bit-identical; the same values transposed give another sum, so the comparison means something |
| arrays, saving and loading | the file has the same bytes as one of 'Matrix', each class reads the file of the other, a broken file leaves the matrix unchanged |
| a chain like in a network: 300 rounds of 8 commands without synchronizing ( more than 2048 commands, they are run on the way ) | bit-identical to the same chain on the CPU |
| `Dispose`, also of a buffer that is still in the recorded commands | twice without error, afterwards `ObjectDisposedException`; the recorded result stays right |
| "Auto" on this computer | WARP |

Counter-check: 9 broken copies ( 7 in the kernels, e.g. the multiplication starting at 1 or the sum in reverse order, 2 in the C# code, e.g. reading without running the recorded commands ) - every one made the test fail.

**Found on the way:** `Matrix.ToArray( matrix, target )` and `MatrixILGPU.ToArray( matrix, target )` filled only their local field, the given `target` stayed empty. Since package 1.6.2 the field is copied into `target` at the end; measured: before `target[ 0 ]` = 0, after the same values as `ToArray( matrix )`.

#### 'MatrixDX' alone, as a mathematical DLL ( package 1.6.3, 18.12.2026 )

Measured on WARP with a second test program; the same program with package 1.6.2 fails exactly in the first three lines ( counter-check ):

| Case | 1.6.2 | 1.6.3 |
|-|-|-|
| 400 dropped matrices [500,500] without `Dispose( )` | 781 MB stay until the program ends | after the first 100 the memory stays the same ( WARP keeps a reserve of about 250 MB ) |
| `Multiply` with a target [1,1100000] and [1100000,1] | throws ( at most 1048560 per side ) | bit-identical to 'Matrix' |
| 300 times `SynchronizeGPU( )` [500,500] without reading | 419 MB held until the next reading | at most 256 MB, then the recorded commands run |
| 20 million elements ( flat, `Transpose` [5000,4000], `MS_Sum` ) | bit-identical | bit-identical |
| four threads at the same time on the shared device | bit-identical to the same chains without threads | the same |
| NaN, ±infinity, ±0, the largest and smallest numbers in every element-wise function | bit-identical to 'Matrix' | the same |

Only difference found: a NaN has the sign bit on the CPU and not on WARP; both are NaN, IEEE 754 leaves this bit open.

#### 'FFN_DX' against 'FFN' and 'FFN_ILGPU' ( package 1.6.4, 18.12.2026 )

Measured on WARP ( 'FFN_DX' ) and the ILGPU CPU accelerator ( 'FFN_ILGPU' ), the parabola dataset, all three networks loaded from the same start network, `Train` per pattern in the same order; three runs with different start networks:

| Case | Result |
|-|-|
| weights after loading | bit-identical ( 12/12 resp. 108/108 ) |
| 200 epochs 2-4-1 | weights bit-identical to 'FFN' and 'FFN_ILGPU' at every check; error per pattern at most 1.1e-16 apart, `Predict` at most 2.8e-14 ( 20 of 21 bit-identical ) |
| 200 epochs 2-10-8-1 | weights at most 8.9e-16 apart ( 27 to 49 of 108 bit-identical ), `Predict` at most 2.8e-14 |
| 'FFN' against 'FFN_ILGPU' in the same runs | the same distance to 'FFN_DX' in every line, so both calculate alike |
| counter-check: 'FFN_DX' one pattern more | weights differ clearly ( 1.6e-5 to 3.2e-3 ) |
| cause of the difference | `Predict` rebuilt on the CPU with the weights of 'FFN': with `ExpDouble` bit-identical to 'FFN_DX' ( 21/21 ), with `Math.Exp` bit-identical to 'FFN' ( 21/21 ), `Math.Exp` against 'FFN_DX' not ( 16/21 ). So the only difference is the sigmoid ( chapter 4 ) |
| `DataNetInit` | learning rates bit-identical to both; a counter-check with other outputs differs |
| `Fit_LocalData`, `Predict_LocalData` | run; `Predict_LocalData` bit-identical to `Predict` |
| saving and loading | a network of 'FFN_DX' loads in 'FFN' and 'FFN_ILGPU' and the other way round; `Predict` at most 2.8e-14 apart ( the sigmoid ) |
| ten error cases ( wrong length, no data, 0 epochs, `Predict` before `Fit`, constant output, learning rate 0, missing file ) | the same exception and message as 'FFN_ILGPU' ( with the class name ) |
| 10000 times `Train` and `Predict` | memory does not grow ( 83 to 85 MB after 2000, 6000 and 10000 ) |
| 300 networks 2-100-100-1 with `using`, 300 more without `Dispose( )` | 85 → 90 MB, without `Dispose` 129 to 134 MB ( the finalizer of 'MatrixDX' frees them ) |
| `Dispose( )`, second `Dispose( )`, `Predict` afterwards | no error, no error, `ObjectDisposedException` like 'FFN_ILGPU' |
| time of 200 epochs `Train` | 2-4-1: 'FFN' 0.07 s, 'FFN_ILGPU' ( CPU accelerator ) 70 to 85 s, 'FFN_DX' ( WARP ) 13.2 to 14.2 s; 2-10-8-1: 0.10 to 0.11 s, 121 to 143 s, 16.6 to 17.5 s. Such small networks are fastest on the CPU |

#### 'FFN_DX_Window' ( package 1.6.5, 18.12.2026 )

Measured like the ILGPU windows, the last run built from the commit `197c8e4`: really shown, but outside the screen, not activated and not in the taskbar; on a laptop with Intel graphics without `double` in DirectX:

| Case | Result |
|-|-|
| menu: "WARP" twice, "graphics card", "Auto" | windows `FFN_DX_CPU_1`, `FFN_DX_CPU_2` on WARP; "graphics card" gives "Error: ... no graphics card number 0 that can calculate in 'double' ..." and no window; `FFN_DX_Auto_1` on WARP |
| two windows in the automatic training at the same time, 6 s | both learn ( 2 → 62 to 76 epochs, two runs ) |
| X on the first during the automatic training | its task ends after 0.6 to 0.7 s, its network is freed ( `Predict` → `ObjectDisposedException` ), the second learns on ( about 80 epochs in 3 s ) |
| "WARP" again | `FFN_DX_CPU_1` again ( the lowest free number, so the saved network is found ) |
| closing the main window | all windows closed, the task of the second ends after 0.6 to 0.7 s, its network freed |
| closing a window for real ( `isNowToEnd` ) during the automatic training | ends after the running generation ( 3.4 to 3.5 s ), the network stays unchanged afterwards, like 'FFN_Window' ( 3.1 s ) and 'FFN_ILGPU_Window' ( 3.4 to 3.6 s ) in the same runs |
| closing the program during "train" ( 100000 epochs ) | the process ends ( Main left 3.6 s after the start of the task, the process gone before 15 s ) |
| foreground window before and after | the same |

#### 'MatrixDX' and 'FFN_DX' on a graphics card ( measured 19.12.2026 with package 1.6.5 )

Measured on an Intel Core i7-14700KF ( 28 threads ) with a NVIDIA GeForce RTX 5060 Ti 16 GB, Windows 11, .NET 11, built from the commit `43f5f3f`. The same tests as above, now with "graphics card"; for 'FFN_ILGPU' "Auto" took the RTX ( CUDA ):

| Case | Result |
|-|-|
| test of all 'MatrixDX' functions ( 256 cases ) | 256 good, 0 errors; the sigmoid against 'Matrix' 176 of 4018 values different by at most 3 ULP, the same as on WARP |
| NaN, infinity, -0.0 in all element functions | bit-identical to 'Matrix' except one: the sigmoid of NaN is NaN on both, but with another sign bit ( CPU `7FF8...`, RTX `FFF8...` ) |
| 20 million elements, `Transpose` 5000 x 4000, `MS_Sum` | bit-identical |
| `Multiply` with 1.1 million on one side | bit-identical |
| four threads at the same time on one device | bit-identical to the same chain without threads |
| a buffer of 270 million `double` ( 2059 MB ) | created, `AddScalar` right at the first and the last value |
| 200 and 400 matrices without `Dispose( )` | process memory 321 → 352 MB, it does not grow with the number ( the finalizer frees them ) |
| 'FFN_DX' against 'FFN' and 'FFN_ILGPU', 200 epochs, saving and loading, ten error cases, 10000 times `Train` and `Predict` | 0 errors, the same results as on WARP; memory 371 / 365 / 367 MB |
| time of 200 epochs `Train` | 2-4-1: 'FFN' 0.02 s, 'FFN_ILGPU' 2.55 s, 'FFN_DX' 6.64 s; 2-10-8-1: 0.02 s, 2.60 s, 6.09 s. One pattern at a time is fastest on the CPU |
| `Predict` of one pattern | 'FFN' 0.007 ms, 'FFN_ILGPU' 0.9 ms, 'FFN_DX' 2.8 ms ( 2-40-20-10-1 ) |

**Many patterns at once ( a block of x ):** a block of inputs as one matrix ( patterns, nodes ) through the network, built in a test from the public functions of the matrix classes ( the package has no function for it yet ):
- For 'FFN', 'FFN_ILGPU' and 'FFN_DX' it gives bit-identical results to `Predict` pattern by pattern.
- With 65536 patterns 'FFN_DX' needs 0.50 ms per 1000 patterns ( 2-40-20-10-1 ) and 4.2 ms ( 10-256-256-3 ). On the CPU one thread needs 6.8 / 157 ms, all 28 threads 1.2 / 14.8 ms.
- The times vary between runs by up to a factor of 2, because other programs used the same graphics card.

**Update 19.12.2026 ( package 1.7.0 ):** a new 'MatrixILGPU' with the value 0 is set to zero on the GPU instead of uploading a table of zeros from the CPU. Measured with the block test, built from the commit `4944f2e`, runs alternating with package 1.6.5:

| 'FFN_ILGPU', ms per 1000 x | 1.7.0 | 1.6.5 | 1.7.0 |
|-|-|-|-|
| 2-40-20-10-1, block 65536 | 1.59 | 2.65 | 1.40 |
| 10-256-256-3, block 4096 | 8.8 | 14.5 | 9.2 |
| 10-256-256-3, block 16384 | 13.4 | 28.7 | 14.7 |
| 10-256-256-3, block 65536 | 15.2 | 32.8 | 16.1 |

The results stay bit-identical to `Predict`, 0 errors. Small blocks and `Predict` of one pattern hardly change. The comparison 'FFN' / 'FFN_ILGPU' / 'FFN_DX' ran again with 0 errors.

**Update 19.12.2026 ( package 1.7.1 ):** 'FFN_ILGPU' has `PredictBlock( inputs, window = 4096 )`: many inputs at once, tiled into windows, with the same result as `Predict` for every input. Use it for simulations over many inputs ( a whole history of bars ). Measured with the block test, built from the commit `b57ad3a`, calling the function of the package:

| Case | Result |
|-|-|
| 700 inputs, windows 1, 7, 256, 699, 700, 701, 4096 | bit-identical to `Predict` ( 700/700 resp. 2100/2100 ), trained and untrained network |
| counter-check: one input changed | exactly that output changes |
| no inputs; wrong length; window 0 | empty result; `ArgumentException`; `ArgumentException` |
| broken copy without the bias | 4 errors ( 0 of 700 bit-identical ), so the test sees the bias |
| time per 1000 inputs, 10-256-256-3 | `Predict` 694 ms, `PredictBlock` 10.3 ms ( window 4096 ); 'FFN' on 28 threads 16.4 ms |
| time per 1000 inputs, 2-40-20-10-1 | `Predict` 731 ms, `PredictBlock` 1.4 ms ( window 65536 ); 'FFN' on 28 threads 1.2 ms |

Why an untrained network: training multiplies the bias with the gradient, so after a few epochs it is practically 0 ( down to 1e-217 ). A missing bias then changes nothing, and only the untrained network ( bias -1 to 1, no normalization, inputs / 10 against a saturated sigmoid ) shows it. 'FFN' and 'FFN_DX' have no `PredictBlock` yet.

**Update 19.12.2026 ( package 1.7.2 ):** 'FFN' and 'FFN_DX' have `PredictBlock` too, built the same way. Measured with the block test, built from the commit `c9ff3d4`, calling the functions of the package in all three networks: 0 errors ( the same cases as above, trained and untrained ). A broken copy without the bias in 'FFN' and 'FFN_DX' gives 8 errors, only in these two. Time per 1000 inputs with window 65536: 'FFN_DX' 0.55 ms ( 2-40-20-10-1 ) and 5.7 ms ( 10-256-256-3 ), 'FFN_ILGPU' 1.4 / 21 ms, 'FFN' 3.6 / 195 ms. 'FFN' gains up to 3.4 times on the small network and nothing on the large one: there the work is the multiplication itself.

#### Learning in blocks ( package 1.7.3, 19.12.2026 )

All three networks have `FitBlock` and `TrainBlock` ( one block of patterns in one learning step ). Measured on an Intel Core i7-14700KF with a NVIDIA GeForce RTX 5060 Ti 16 GB ( "Auto" for 'FFN_ILGPU' and 'FFN_DX' ), built from the commit `c136d30`, with a test that calls the functions of the package, each network without and with normalization, on a parabola ( 21 patterns, 2-40-20-10-1 ) and a wave ( 40 patterns, 2-20-20-2 ):

| Case | Result |
|-|-|
| block 1 against `Train` in the same order, 3 epochs | bit-identical weights and bias, the same error sum |
| block 2, 5 and all patterns against the mean of single steps: each pattern learned with `Train` in a copy of the same start network | equal to at most 5e-16 relative ( the rounding of `double` ); counter-check: the sum instead of the mean differs by 3.5e-3 to 0.93 |
| `FitBlock` with block 1, 4, all patterns and 64 ( more than the patterns ) against the same random order with `TrainBlock` | bit-identical, the last block of an epoch is smaller, `epochsNumber` counts the epochs |
| loading a network with other layers after `TrainBlock` | the next block is bit-identical to a freshly loaded network |
| error cases: block outside the index, wrong length of input or output, block 0, 0 epochs, different counts of inputs and outputs, no data | `ArgumentException` resp. `ArgumentOutOfRangeException` with the reason; counter-check: 21 patterns with block 8 work |
| eleven broken copies ( no mean, bias without the mean, no learning rate of the previous layer, last block too large, buffers not freed when loading, no bias in the forward pass, no learning rate, error without root, no upload of the inputs, no download of the rows, always the first pattern ) | each is found: 3 to 48 errors of 132 checks, the GPU-only ones only in 'FFN_ILGPU' and 'FFN_DX' |

The test with all results is 132 of 132 good.

**Learning quality** ( 'FFN', normalized, mean absolute error divided by the range of the outputs, median of 4 start networks ):

| Data | `Fit` | block 1 | block 2 | block 4 | block 8 | block 16 | all patterns |
|-|-|-|-|-|-|-|-|
| parabola, the same number of learning steps ( 42000 ) | 0.052 | 0.051 | 0.047 | 0.033 | 0.033 | | 0.030 |
| parabola, the same number of epochs ( 2000 ) | | 0.051 | 0.128 | 0.253 | 0.277 | | 0.280 |
| wave, the same number of learning steps ( 80000 ) | 0.120 | 0.121 | | 0.120 | 0.120 | 0.121 | 0.120 |
| wave, the same number of epochs ( 2000 ) | | 0.121 | | 0.130 | 0.149 | 0.166 | 0.194 |

With the same number of learning steps a block learns at least as well as live learning, on the parabola better. With the same number of epochs it learns less, because a block is one step. On the wave all reach about 0.12: that is the limit of this small network, not of the way of learning.

**Speed** ( `TrainBlock`, patterns per second, 16384 random patterns, about 3 s per point; other programs used the graphics card, so the numbers vary ):

| Network | block | 'FFN' | 'FFN_ILGPU' | 'FFN_DX' |
|-|-|-|-|-|
| 2-40-20-10-1 | 1 | 34,000 | 1,300 | 150 |
| | 256 | 227,000 | 132,000 | 12,000 |
| | 4096 | 194,000 | 346,000 | 224,000 |
| | 16384 | 198,000 | 283,000 | 403,000 |
| 10-256-256-3 | 1 | 1,000 | 1,000 | 100 |
| | 64 | 2,100 | 29,000 | 3,400 |
| | 1024 | 2,000 | 49,000 | 45,000 |
| | 4096 | 1,700 | 48,000 | 67,000 |
| | 16384 | 800 | 25,000 | 62,000 |
| 41-62-50-38 | 1 | 9,300 | 1,400 | 150 |
| | 256 | 20,000 | 96,000 | 22,000 |
| | 16384 | 17,000 | 128,000 | 233,000 |

The tile sizes found: on the CPU a block brings up to 6 times the speed and nothing more from about 16 to 256 patterns. 'FFN_ILGPU' is fastest from 256 to 4096 patterns, on the large network slower again with 16384. 'FFN_DX' needs 4096 to 16384 patterns: each block costs it about 10 to 15 ms, also a small one. Measured were the block sizes 1, 4, 16, 64, 256, 1024, 4096 and 16384; the table shows a part of them. **Update 19.12.2026 ( package 1.7.4 ):** all of them, measured again after the fix below, are in the next section.

#### Learning in blocks faster ( package 1.7.4, 19.12.2026 )

**Why a block was slow on the GPU.** `TrainBlock` repeats the learning rates and the bias of each layer for every pattern of the block ( one row per pattern ). Up to 1.7.3 it did that per block over the CPU-side: download the row, write it `count` times, upload it. In 'FFN_DX' every download is a full round trip to the graphics card ( readback buffer, flush, fence ). Measured step by step with a copy of 'FFN_DX' on the RTX 5060 Ti ( one `TrainBlock`, milliseconds, the same results bit-identical ):

| Network | block | before | without the copies of rates and bias |
|-|-|-|-|
| 2-40-20-10-1 | 16 | 10.16 | 6.47 |
| 2-40-20-10-1 | 4096 | 27.89 | 20.42 |
| 10-256-256-3 | 16 | 10.21 | 4.87 |
| 10-256-256-3 | 4096 | 58.89 | 48.04 |
| 10-256-256-3, normalized | 16 | 14.30 | 6.61 |
| 10-256-256-3, normalized | 4096 | 42.42 | 12.62 |

**The fix**, the same in 'FFN_ILGPU' and 'FFN_DX' ( the calculation itself is not changed ):
- The rows of learning rates are uploaded once per block size and kept; `DataNetInit` and `SetLearningRate` make them be uploaded again.
- After a block of more than one pattern the bias was calculated on the CPU-side and uploaded, so the CPU-side is current: the next block does not download it again. `Train`, a block of one pattern ( calculated on the GPU ) and loading a network mark the CPU-side as old.

**Tests**, built from the commit `32141b5` ( `1.7.4+32141b5…` ), on the Intel Core i7-14700KF with the RTX 5060 Ti:

| Case | Result |
|-|-|
| all cases of package 1.7.3 ( table "Learning in blocks" ) | 0 errors |
| new: a mixed sequence on 'FFN_ILGPU' and 'FFN_DX' against 'FFN' ( the same network file ): `TrainBlock` of different sizes, `Train` of one pattern between them, a block of one pattern, `SetLearningRate` twice, `DataNetInit`; parabola and wave | equal to at most 1.3e-16 relative, the error sums equal to at most 3e-15 ( the rounding of `double` ) |
| the whole test | 136 of 136 good |

The broken copies were made from the same code before its version numbers were set ( only the comments differ ).
| broken copy: `SetLearningRate` does not upload the rates again | 4 errors ( the new case ) |
| broken copy: `Train` does not mark the CPU-side of the bias as old | 4 errors ( the new case, 5.7e-7 to 2e-6 relative ) |
| broken copy: the bias is never downloaded again | 8 errors ( the cases of 1.7.3; the new case does not find it, probably because the bias becomes very small when it is multiplied with its gradient ) |
| broken copy: `DataNetInit` does not upload the rates again | 4 errors ( the new case ) |

**Speed** ( `TrainBlock`, patterns per second, 16384 random patterns, about 3 s per point, two runs of the same build one after the other; run 1 / run 2 ):

| Network | block | 'FFN' | 'FFN_ILGPU' | 'FFN_DX' |
|-|-|-|-|-|
| 2-40-20-10-1 | 1 | 45,496 / 42,893 | 1,498 / 1,803 | 175 / 358 |
| | 4 | 111,254 / 95,749 | 3,382 / 5,034 | 422 / 846 |
| | 16 | 161,092 / 166,489 | 17,060 / 18,889 | 2,031 / 4,306 |
| | 64 | 211,396 / 222,363 | 61,271 / 67,728 | 10,672 / 17,743 |
| | 256 | 236,161 / 227,553 | 186,610 / 191,037 | 47,170 / 61,276 |
| | 1024 | 236,231 / 223,226 | 306,356 / 323,317 | 96,053 / 236,015 |
| | 4096 | 230,881 / 223,389 | 494,596 / 466,083 | 415,560 / 625,738 |
| | 16384 | 221,989 / 213,373 | 390,568 / 393,837 | 711,995 / 913,827 |
| 10-256-256-3 | 1 | 1,120 / 1,171 | 1,339 / 1,277 | 219 / 135 |
| | 4 | 1,670 / 1,753 | 4,302 / 4,159 | 311 / 302 |
| | 16 | 1,998 / 2,144 | 15,140 / 14,799 | 1,370 / 2,025 |
| | 64 | 2,080 / 2,258 | 39,512 / 39,219 | 6,105 / 10,723 |
| | 256 | 2,171 / 2,256 | 70,804 / 71,401 | 11,089 / 25,317 |
| | 1024 | 2,103 / 2,232 | 78,082 / 81,179 | 48,033 / 30,320 |
| | 4096 | 1,724 / 1,953 | 76,384 / 78,234 | 57,425 / 97,327 |
| | 16384 | 853 / 878 | 35,985 / 36,334 | 61,508 / 70,130 |
| 41-62-50-38 | 1 | 10,503 / 10,000 | 2,050 / 2,041 | 151 / 80 |
| | 4 | 16,658 / 15,540 | 6,616 / 6,501 | 299 / 234 |
| | 16 | 19,783 / 20,186 | 24,566 / 24,626 | 2,055 / 1,824 |
| | 64 | 20,508 / 21,248 | 71,656 / 77,194 | 4,951 / 11,135 |
| | 256 | 21,258 / 21,982 | 152,376 / 163,099 | 11,871 / 8,816 |
| | 1024 | 21,346 / 21,159 | 198,214 / 179,428 | 35,866 / 103,983 |
| | 4096 | 20,695 / 21,433 | 225,442 / 230,579 | 96,762 / 128,477 |
| | 16384 | 20,287 / 19,505 | 198,375 / 203,084 | 172,647 / 281,045 |

![TrainBlock speed, network 10-256-256-3](https://raw.githubusercontent.com/MarcTolkmitt/MatrixFFN/master/images/trainblock-10-256-256-3.png)

![TrainBlock speed, network 41-62-50-38](https://raw.githubusercontent.com/MarcTolkmitt/MatrixFFN/master/images/trainblock-41-62-50-38.png)

'FFN' and 'FFN_ILGPU' repeat their numbers within about 15 % from block 16 on ( with blocks of 1 and 4 'FFN_ILGPU' up to 1.5 times ). 'FFN_DX' does not: the same build gives up to 5 times other numbers in two runs ( e.g. 10-256-256-3 with block 256: 11,089 and 25,317 ); the cause was not found. Read its numbers as a range.

**Before and after the fix.** 'FFN_ILGPU' of package 1.7.3 and 1.7.4 measured one after the other in both orders: the fix is faster in both, by 1.2 to 1.6 times on 2-40-20-10-1, 1.1 to 1.6 times on 10-256-256-3 and 1.25 to 1.46 times on 41-62-50-38. For 'FFN_DX' the fix gave mostly 1.4 to 2.9 times, but with its scatter single points between 0.5 and 11.9 times; that comparison is not reliable.

![FFN_ILGPU before and after the fix](https://raw.githubusercontent.com/MarcTolkmitt/MatrixFFN/master/images/ffn-ilgpu-1.7.3-1.7.4.png)

**Which block size.** Fastest on this computer: 'FFN' from 64 patterns on ( more brings little, the large network gets slower from 4096 ), 'FFN_ILGPU' from 1024 to 4096, 'FFN_DX' from 4096 to 16384. The windows start with 64, 1024 and 4096. On another computer measure again with the test; a block is one learning step, so a larger block needs more epochs ( next table ). **Update 20.12.2026 ( package 1.8.1 ):** the windows start with 1 and offer these sizes in a list ( "The block size list in the windows" ).

**Learning quality** with package 1.7.4 ( 'FFN', normalized, mean absolute error divided by the range of the outputs, 4 start networks: median ( best - worst ); run 1 and run 2 with other start networks ):

| Data | way | run 1 | run 2 |
|-|-|-|-|
| parabola | `Fit`, 2000 epochs | 0.0505 ( 0.0416 - 0.0853 ) | 0.0532 ( 0.0419 - 0.2809 ) |
| | block 1, 2000 epochs ( 42000 steps ) | 0.0442 ( 0.0385 - 0.1614 ) | 0.0521 ( 0.0425 - 0.2809 ) |
| | block 2, 42000 steps | 0.0300 ( 0.0229 - 0.0825 ) | 0.0401 ( 0.0294 - 0.2753 ) |
| | block 2, 2000 epochs | 0.0596 ( 0.0329 - 0.0957 ) | 0.0716 ( 0.0561 - 0.2808 ) |
| | block 4, 42000 steps | 0.0320 ( 0.0241 - 0.0882 ) | 0.0449 ( 0.0330 - 0.2542 ) |
| | block 4, 2000 epochs | 0.2411 ( 0.1081 - 0.2638 ) | 0.2417 ( 0.1912 - 0.2816 ) |
| | block 8, 42000 steps | 0.0287 ( 0.0250 - 0.0807 ) | 0.0394 ( 0.0245 - 0.0570 ) |
| | block 8, 2000 epochs | 0.2753 ( 0.2628 - 0.2788 ) | 0.2777 ( 0.2733 - 0.2803 ) |
| | block 21 ( all ), 42000 steps | 0.0286 ( 0.0246 - 0.0734 ) | 0.0401 ( 0.0248 - 0.0549 ) |
| | block 21 ( all ), 2000 epochs | 0.2800 ( 0.2788 - 0.2807 ) | 0.2803 ( 0.2798 - 0.2806 ) |
| wave | `Fit`, 2000 epochs | 0.1213 ( 0.1205 - 0.1219 ) | 0.1205 ( 0.1202 - 0.1252 ) |
| | block 1, 2000 epochs ( 80000 steps ) | 0.1221 ( 0.1206 - 0.1238 ) | 0.1219 ( 0.1191 - 0.1244 ) |
| | block 4, 80000 steps | 0.1214 ( 0.1196 - 0.1224 ) | 0.1206 ( 0.1194 - 0.1215 ) |
| | block 4, 2000 epochs | 0.1349 ( 0.1246 - 0.1505 ) | 0.1308 ( 0.1233 - 0.1532 ) |
| | block 8, 80000 steps | 0.1214 ( 0.1196 - 0.1224 ) | 0.1204 ( 0.1196 - 0.1207 ) |
| | block 8, 2000 epochs | 0.1568 ( 0.1440 - 0.1806 ) | 0.1505 ( 0.1433 - 0.1761 ) |
| | block 16, 80000 steps | 0.1215 ( 0.1195 - 0.1227 ) | 0.1206 ( 0.1196 - 0.1214 ) |
| | block 16, 2000 epochs | 0.1736 ( 0.1637 - 0.1945 ) | 0.1682 ( 0.1648 - 0.1895 ) |
| | block 40 ( all ), 80000 steps | 0.1213 ( 0.1195 - 0.1223 ) | 0.1205 ( 0.1196 - 0.1206 ) |
| | block 40 ( all ), 2000 epochs | 0.2023 ( 0.1907 - 0.2143 ) | 0.2007 ( 0.1941 - 0.2084 ) |

![Learning quality on the parabola](https://raw.githubusercontent.com/MarcTolkmitt/MatrixFFN/master/images/quality-parabola.png)

The same picture as with 1.7.3: with the same number of learning steps a block learns at least as well as `Fit`, with the same number of epochs it learns less. A single start network can stay bad ( worst 0.28 on the parabola: it did not learn ); the median shows the usual case.

The charts are drawn with PowerPoint from the numbers of these tables.

#### Chain equations ( package 1.7.4, 19.12.2026 )

Data sets of the chain equation f( x ) = m0·x^0 + m1·x^1 + ... + mn·x^n, 21 rows x = -10 ... 10, inputs ( x, x ), one output, as Excel files without header: x^2 to x^6, the chain with all m = 1 ( degree 2 to 14, largest value 1.1e14 ) and the chain with m_k = 10^( n - k ) ( every term reaches the same size at the border, degree 3 to 14, largest value 1.5e15 ). Measured with a test that calls the functions of the package built from `0844b2c`:

| Case | Result |
|-|-|
| loading each of the 22 files with `LoadDataFromExcel( file, 0, false, 2, 1 )` against the formula | all 22 equal; counter-check against the formula with the other m: unequal; no Excel process left |
| 'FFN_ILGPU' and 'FFN_DX' against 'FFN' from the same network file ( 2-40-20-10-1, normalized ), `FitBlock` with block 1 and 21, the same random order, 200 epochs, all 22 data sets | 88 of 88 good: weights and bias equal to at most 3.3e-15 relative, `Predict` to at most 1.2e-13, the same error sums |

**Learning** ( 'FFN', normalized, 16 start networks per case, `Fit` 6000 epochs against `FitBlock` with block 4 and 21 at the same number of learning steps; "learned" = mean error below 0.27 times the error of an output that is always the mean ):

| Data | 2-40-20-10-1: `Fit` / block 4 / block 21 | degree - 1 hidden layers of 21: `Fit` / block 4 / block 21 |
|-|-|-|
| x^2 | 14 / 15 / 16 | 0 / 0 / 0 |
| x^3 | 12 / 12 / 12 | 0 / 0 / 0 |
| x^4 | 11 / 15 / 15 | 12 / 15 / 16 |
| x^5 | 2 / 2 / 3 | 11 / 2 / 0 |
| x^6 | 8 / 12 / 13 | 3 / 9 / 11 |
| chain 2 | 3 / 5 / 8 | 0 / 0 / 0 |
| chain 3 | 13 / 13 / 12 | 0 / 0 / 0 |
| chain 4 | 8 / 11 / 15 | 4 / 4 / 11 |
| chain 5 | 2 / 2 / 2 | 7 / 3 / 1 |
| chain 6 | 7 / 10 / 12 | 4 / 5 / 14 |
| chain 8 / 10 / 12 / 14 | 11 / 11 / 12, 13 / 13 / 15, 6 / 9 / 9, 3 / 11 / 10 | |
| equal chain 3 | 16 / 16 / 16 | 16 / 16 / 16 |
| equal chain 4 | 15 / 16 / 15 | 11 / 13 / 1 |
| equal chain 5 | 16 / 16 / 16 | 16 / 16 / 16 |
| equal chain 6 | 15 / 16 / 15 | 6 / 14 / 16 |
| equal chain 8 / 10 / 12 / 14 | 16 / 16 / 15, 15 / 15 / 15, 16 / 15 / 13, 13 / 13 / 10 | |

What the numbers show: the three networks calculate these data sets equally, also with values up to 1.5e15 ( the normalization brings them into the range of the sigmoid ). The chain with equal terms is learned by nearly every network; with m = 1 the steep border dominates, and degree 5 is hard for the fixed network ( 2 of 16 ). Blocks at the same number of learning steps learn about as well as `Fit`, often more networks ( chain 4: 8 against 15, chain 14: 3 against 11 ); exceptions are in the deep networks ( x^5: 11 against 0, chain 5: 7 against 1, equal chain 4: 11 against 1 ). A network with only one or two hidden layers of 21 does not learn x^2, x^3 and the chains 2 and 3 in 6000 epochs ( 0 of 16 ): with one layer the error stays that of the mean output ( 1.0 times ), with two layers at about half of it. One run each, 16 start networks: differences of 2 or 3 networks are within chance.

**Between the integers** ( 20.12.2026, package 1.8.0, the same calculation as 1.7.4 ): learned at the 21 integers x = -10 ... 10 like above ( `Fit` 6000 epochs and block 4 at the same number of steps, 16 start networks ), then checked at the 180 points between them, x = -9.9, -9.8 ... 9.9 without the integers, against the formula. G = mean error at the integers, Z = between them, border = between them with |x| > 9, all divided by the error of the mean output; median of the 16 networks:

| Data | network | way | learned at integers / between / both | G | Z | border |
|-|-|-|-|-|-|-|
| x^2 | 2-40-20-10-1 | `Fit` | 15 / 15 / 15 | 0.119 | 0.104 | 0.094 |
| x^3 | 2-40-20-10-1 | `Fit` | 11 / 11 / 11 | 0.208 | 0.194 | 0.263 |
| x^4 | 2-40-20-10-1 | block 4 | 15 / 15 / 15 | 0.094 | 0.070 | 0.144 |
| x^5 | 2-21-21-21-21-1 | `Fit` | 7 / 8 / 7 | 0.286 | 0.247 | 0.409 |
| x^6 | 2-40-20-10-1 | block 4 | 10 / 12 / 10 | 0.093 | 0.073 | 0.279 |
| chain 4 | 2-40-20-10-1 | block 4 | 11 / 11 / 11 | 0.084 | 0.071 | 0.171 |
| chain 6 | 2-21-21-21-21-21-1 | `Fit` | 2 / 2 / 2 | 0.996 | 0.845 | 2.339 |
| chain 10 | 2-40-20-10-1 | block 4 | 13 / 13 / 13 | 0.084 | 0.064 | 0.363 |
| chain 12 | 2-40-20-10-1 | `Fit` | 5 / 9 / 5 | 0.322 | 0.204 | 0.980 |
| chain 14 | 2-40-20-10-1 | `Fit` | 2 / 5 / 2 | 0.486 | 0.350 | 1.016 |
| equal chain 3 | 2-40-20-10-1 | `Fit` | 16 / 16 / 16 | 0.038 | 0.032 | 0.046 |
| equal chain 5 | 2-21-21-21-21-1 | `Fit` | 16 / 16 / 16 | 0.028 | 0.025 | 0.060 |
| equal chain 14 | 2-40-20-10-1 | block 4 | 15 / 15 / 15 | 0.065 | 0.049 | 0.180 |

The table shows a selection; all 72 cases ( 22 data sets, both topologies, both ways ) are in the measurement of the journal. What they show:

- A network that learned the integers also hits the points between them: all 675 networks ( of 72 cases x 16 ) that learned the integers learned the points between too, none missed them. 23 networks more learned only between them ( in 16 cases, most in chain 12 and chain 14 with `Fit`: 5 against 9 and 2 against 5 ); in the other 56 cases exactly the same networks learned both.
- Between the integers the error is even a little smaller: Z / G of the learned networks is mostly 0.7 to 0.95. Part of this comes from G containing the borders x = ±10, where the error is largest; Z reaches only to ±9.9.
- At the border the error is largest, mostly 1.5 to 3 times Z, most of all for high degrees ( x^6, chain 8 to 14 ): there the functions are steepest.
- One exception: chain 6 with five hidden layers of 21. Its few learned networks hit the integers clearly better than the points between ( Z / G 3.96 with `Fit`, 3.29 with block 4 ), though still below the limit of "learned"; probably they learned the 21 points nearly by heart. x^6 with the same deep network shows it a little with block 4 ( 1.27 ).
- As above, one or two hidden layers of 21 learn x^2, x^3 and the chains 2 and 3 neither at the integers nor between them.

#### The block size list in the windows ( package 1.8.1, 20.12.2026 )

The field "block size ( 1 = Fit )" of the three windows became a list ( `ComboBox` that can be typed into ): 1, 8, 16, 32 and the fastest size of the network. It starts with 1. Clicked with UI automation in a test program built against the package, the windows outside the screen and not activated:

| Case | 'FFN_Window' | 'FFN_ILGPU_Window' | 'FFN_DX_Window' |
|-|-|-|-|
| list | 1, 8, 16, 32, 64 | 1, 8, 16, 32, 1024 | 1, 8, 16, 32, 4096 |
| starts with 1, can be typed into, locked before "init", free after "init" and "parabola" | good | good | good |
| "train" with 1 ( `Fit` ), with 8 chosen and with 16 typed: epochs +50 / +50 / +30 | good | good | good |
| empty, "0" and "abc": the last valid size stays | good | good | good |
| the program never became the active window | good | good | good |
| counter-check with package 1.7.4 ( text field ) | the list is missing: 4 errors |

**Small block sizes** ( `TrainBlock`, patterns per second, one run, package 1.7.4, the same calculation ):

| Network | block | 'FFN' | 'FFN_ILGPU' | 'FFN_DX' |
|-|-|-|-|-|
| 2-40-20-10-1 | 1 / 8 / 16 / 32 | 43,577 / 124,979 / 153,954 / 229,217 | 1,660 / 7,043 / 18,478 / 27,042 | 75 / 422 / 613 / 1,646 |
| 10-256-256-3 | 1 / 8 / 16 / 32 | 851 / 1,988 / 2,127 / 2,234 | 1,359 / 7,610 / 14,142 / 29,859 | 131 / 437 / 1,301 / 2,085 |
| 41-62-50-38 | 1 / 8 / 16 / 32 | 11,418 / 19,520 / 20,490 / 20,691 | 2,222 / 13,626 / 25,334 / 44,930 | 182 / 2,523 / 6,194 / 12,807 |

**Why the windows start with 1:** on the parabola of the demo ( 21 patterns, 'FFN', 2000 epochs, 4 start networks ) `Fit` reaches a median error of 0.10, blocks of 8 and 16 stay at 0.28 ( not learned ); at the same number of learning steps the best networks with block 8 to 21 reach 0.03 against 0.05 with `Fit`.

**The focus.** While clicking, the test noted every change of the active window. Each network window took it three times for 10 to 700 ms when it was opened: its zoom windows ( `CanvasTopic`, two `CanvasChart` ) were shown and closed once in their constructor ( `CanvasWindow`, since 2023 ). They are now shown with `ShowActivated = false` and set back to `true` afterwards, so the double-click on a chart still brings its zoom window to the front ( not clicked, it would have taken the focus of the user ). Before: 9 times the active window, 51 good and 1 error; afterwards 0 times, 52 good. The zoom windows still appear for a moment.

#### The views of the value chart ( package 1.8.2, 20.12.2026 )

Until 1.8.1 the value chart showed one input against one output as a curve. A network with more inputs was shown only along one of them, the others hidden in the points. Since 1.8.2 the right mouse button on the chart ( small one and zoom window ) chooses the view, the input on the x-axle, the input on the y-axle and the output:

| View | What it shows | needs |
|-|-|-|
| curve ( like before ) | the chosen input to the chosen output, data and prediction | - |
| target to prediction | every pattern as point, target on x, prediction on y; a perfect network lies on the diagonal, the title gives the mean error | 'predict' once |
| slice | one input runs over its range, the others stand on fixed values ( start: mean of the patterns ); the patterns near the slice are drawn stronger | 'predict' once |
| heat map | two inputs as area, the output as color ( 41 x 41 predictions, 81 x 81 in the zoom window ), the patterns with the color of their target | two inputs |
| 3D surface | the same as height and color, turned with the left mouse button ( `Viewport3D` ) | two inputs |
| matrix of input pairs | one small heat map for every pair of the first 6 inputs, one color scale | two inputs |
| parallel coordinates | every input, the target and the prediction as vertical axle, every pattern a line colored by its error | 'predict' once |

In the zoom window a slider for every input that is not on an axle moves its fixed value ( at most 12; "fixed inputs: mean of the patterns" sets them back ). The views calculate with `Predict` of the network; the window gives the chart all patterns and the network with each 'predict' ( `CanvasChart.DataSetNetwork` ). While the automatic training runs the menu and the sliders are locked, so no `Predict` runs beside `Fit`. 'Curve' draws exactly as before; the other two windows ( 'FFN_ILGPU_Window', 'FFN_DX_Window' ) do not give the network yet and show only the curve.

Clicked in a test program built against the package, the window outside the screen and not activated ( 2-10-8-1 on the parabola, 300 epochs; a network 5-10-1 on y = x0·x1 + x2 with 60 patterns; the automatic training; a deep network 14-21x14-1 ):

| Case | Result |
|-|-|
| without network data only 'curve' can be chosen, after 'predict' all 7 | good |
| every view chosen by its menu item, drawn in the small chart and the zoom window as its own layer, no error text | 2 inputs: 6 of 6, 5 inputs: 6 of 6 |
| sliders in the zoom window ( slice / heat map / 3D / matrix ) | 1 / 0 / 0 / 0 with 2 inputs, 4 / 3 / 3 / 0 with 5 inputs, as expected |
| a slider moved: one fixed value changes, the small chart is drawn new, the slider stays | 5 of 5 |
| matrix of input pairs with 5 inputs | 10 heat maps |
| the same input on x and y | y moves to the next input, no error |
| 'curve' after all views and 'predict' with 'curve' | the same elements as before the first view ( 141 ) |
| during the automatic training / after "stop" | menu locked, 0 views free / free again |
| drawing time, small chart: 2-10-8-1 / 5-10-1 / 14-21x14-1 | heat map 96 / 18 / 151 ms, 3D 35 / 31 / 50 ms, matrix 12 / 58 / 475 ms, the others below 20 ms |
| the program became the active window | never |
| counter-check: a copy of the package whose views never draw | 20 errors |

Not covered: the real right click and the drag of the 3D surface with the mouse ( the menu was filled and its items clicked by the test ); the views in the window with data loaded from Excel ( given to the chart directly in the test ); several outputs.

#### The variants against their model ( package 1.11.1, 24.12.2026 )

The whole project was read against its model: 'Matrix' and 'FFN' on one side, each variant on the other. For the comparison the class names in copies of the source files were replaced, so that only real differences are left:

| Pair | What differs |
|-|-|
| 'FFN_DX' against 'FFN_ILGPU', 'DataNetDX' against 'DataNetILGPU', 'FFN_DX_Window' against 'FFN_ILGPU_Window' | the type of the device, the version, comments |
| 'FFN_ILGPU' against 'FFN' | the device, the synchronization of CPU-side and GPU-side, `Dispose( )` |
| 'FFN_ILGPU_Window' against 'FFN_Window' | an own device and network per window, the closing with `Dispose( )` after the running work |
| the three XAML files | the version and the fastest block size in the list |

What was found on the way is corrected in the model and in its variants alike:

| Where | Before | Since 1.11.1 |
|-|-|-|
| `ToString( )` of the three networks | the separator line at the start was overwritten | it starts with the separator line |
| `Predict_LocalData`, `Train_LocalData`, `Fit_LocalData` of the three networks | without loaded data a `NullReferenceException`, with a number outside of the data an `IndexOutOfRangeException` | an `ArgumentException` that says what is missing |
| `FromArray( doubles, target )` of the three matrix classes | a target with Y-size 0 gave an `IndexOutOfRangeException` | an `ArgumentException` |
| `PartArray` | a loop in 'FFN', LINQ in the two variants | LINQ in all three |
| "epochs" in the 'FFN_ILGPU_Window' and the 'FFN_DX_Window' | fixed | set from the layers of the network like in the 'FFN_Window' ( 250, from three hidden layers on 2500 ) |
| 'MatrixILGPU' | the loading of the kernels stood in every constructor, no copy constructor | one function `LoadKernels`, a copy constructor like 'Matrix' and 'MatrixDX'; `AddMatrix( m1, m2, target )` is the function itself, `AddMatrix_target` stays as its older name ( removed in 1.11.10 ) |
| names and texts in 'FFN_ILGPU', 'FFN_DX' and 'MatrixILGPU' ( package 1.11.7 ) | the field `normaliseData` and the parameter `normalise`, "construction side" and "Font-end" in comments, the text "shape( m1 ) != shape( m2 )" in two exceptions | `normalizeData`, `normalize`, the comments and the exception texts as in 'FFN' and 'Matrix' |

Tested with a console program built against the package, ILGPU on its CPU accelerator and DirectX 12 on WARP:

| Case | Result |
|-|-|
| `ToString( )` of the three networks | 3 of 3 |
| the functions on local data without data, with a number outside, loaded but not prepared; counter-check with data | 30 of 30 |
| `FromArray` into a target with Y-size 0 and with a wrong X-size; counter-check with Y-size 1, the GPU-side calculates with it | 7 of 7 |
| `Train` after `Train_LocalData` leaves the local data as they are | 4 of 4 |
| `PartArray` of the three networks | 3 of 3 |
| 'MatrixILGPU': all constructors calculate, the copy has its own data on both sides, both names of `AddMatrix` give the same | 10 of 10 |
| counter-check: the same test against the package before | 27 errors |

Not covered: the two windows were not clicked, no graphics card, the way over Excel. `PartArray` with data shorter than both parts together now gives a shorter field instead of an `IndexOutOfRangeException` ( like the variants did before ); that case is not in the test.

Package 1.11.2 let `FFN.Train` write into the matrices it already has instead of creating two per pattern; 1.11.3 took that back, because it needed an extra field only for a `Train` after a `Train_LocalData`, and the gain was not measured.

#### Several 'FFN_Window' ( package 1.11.6, 24.12.2026 )

Until 1.11.5 the demo kept one 'FFN_Window': a second click on "Open the FFN window" only brought it to the front, while the windows of 'FFN_ILGPU' and 'FFN_DX' could be opened several times. Now all three behave alike:

| | until 1.11.5 | since 1.11.6 |
|-|-|-|
| a click on "Open the FFN window" | shows the one window | opens a new window with its own network |
| network file | `FFN.network` | `FFN.network`, then `FFN_2.network`, `FFN_3.network`, ... ( the lowest free number ) |
| title | "FFN_Window" | "FFN_Window - " and the network file |
| X on the window in the demo | hides it, the network stays | ends it; a trained network that was not saved is gone ( it is saved after "train" and with "Save", as before ) |

For that the 'FFN_Window' has a second constructor with the name of its network file and the field `networkName`, like the 'FFN_ILGPU_Window'. The constructor without parameters and the hiding on X are unchanged for programs that use the window themselves; the demo sets `isNowToEnd` on each window it opens.

Not covered: this was built without warnings and the code read, but the windows were not clicked. **Update 25.12.2026 ( package 1.11.10 ):** clicked with UI automation ( table "The windows clicked" ).

#### The variants in the form of their model ( package 1.11.8, 24.12.2026 )

'Matrix' and 'FFN' were written first, the variants followed later and were not always brought along. In 1.11.8 every variant was compared again with its model, the class names replaced in copies, and everything that the device does not need was written as in the model:

| Where | Before | Since 1.11.8 |
|-|-|-|
| `InitLocalData` of 'FFN_ILGPU' and 'FFN_DX' | the normalized data first in two extra fields, then one loop with a branch per pattern | as in 'FFN': one block for normalized and one for raw data, `NormInputArray` / `NormOutputArray` inside `FromArray`; the old local matrices are still freed first |
| `LoadDataFromExcel` of 'FFN_ILGPU' and 'FFN_DX' | the headers were always taken, other comments | as in 'FFN': the headers only with `useHeaders`, otherwise "input" / "output" |
| head, usings and comments of 'FFN_ILGPU' and 'FFN_DX' | other order of the usings, other wording in some comments | as in 'FFN'; only the device, the synchronization and `Dispose( )` differ |
| `MS_Sum` of 'MatrixILGPU' | parameter `matrixILGPU` | `matrix`, as in 'Matrix' and 'MatrixDX' |
| exceptions of `Multiply` in 'MatrixILGPU' | own wording of the condition | the text of 'Matrix' |
| `DataNetILGPU`, `DataNetDX` | `else` on two lines | as in 'DataNet' |
| 'FFN_ILGPU_Window', 'FFN_DX_Window' | the field `networkName` further down | after the version, as in 'FFN_Window' |

Kept on purpose, because the device needs it: the device and its choice, the GPU-side with its synchronization, `Dispose( )` and the freeing of GPU buffers, `netLayers0IsLocal` in the two variants, the kernels of 'MatrixILGPU' and 'MatrixDX', the closing of the variant windows with `Dispose( )` after the running work, and the fastest block size in the lists of the windows ( measured per device ). `MatrixILGPU.SubtractScalar` uses the kernel of `AddScalar` with `-value` ( bitwise the same in `double` ).

Tested with the console program of 1.11.1, now with a part for `InitLocalData`:

| Case | Result |
|-|-|
| the tests of 1.11.1 | 57 of 57 |
| `InitLocalData` of the three networks, normalized and raw: the local matrices are the data | 6 of 6 |
| counter-check: the normalization changes the values | 3 of 3 |
| counter-check: a broken copy of 'FFN_ILGPU' that does not normalize the inputs | 1 error, the normalized case of 'FFN_ILGPU' |

Not covered: the windows were not clicked, no graphics card, the way over Excel.

#### `MS_Sum` of the three matrix classes, the variants checked against their model ( package 1.11.9, 24.12.2026 )

The same random values from -1 to 1 in 'Matrix', 'MatrixILGPU' and 'MatrixDX', then `MS_Sum`. 'MatrixDX' adds in the order of 'Matrix', 'MatrixILGPU' lets every thread add with `Atomic.Add`, in no fixed order. Measured once on the CPU accelerator and WARP, once on a NVIDIA RTX 5060 Ti ( CUDA and DirectX 12 ):

| Size | 'MatrixDX' against 'Matrix' | 'MatrixILGPU' against 'Matrix', relative ( CPU accelerator / RTX ) |
|-|-|-|
| 3x3 | bit-identical | 0 / 0 |
| 100x100 | bit-identical | 1.2e-15 / 2.5e-15 |
| 500x500 | bit-identical | 1.6e-15 / 2.0e-16 |
| counter-check: one value changed | another sum | - |

So 'MatrixILGPU' gives the sum to the rounding of `double`, not bit for bit; the networks are not touched by that, their comparison runs over the error per pattern ( table "Regression" ).

Why it can not be bit for bit ( 25.12.2026 ): 'MatrixILGPU' calculates with `double` ( Float64 ) like 'Matrix'; the precision is the same. Every addition of two `double` values is rounded to the last digit, so ( a + b ) + c and a + ( b + c ) may differ in that digit. 'Matrix' adds in a loop, always in the same order. In 'MatrixILGPU' every thread adds its square with `Atomic.Add` into one element, and the graphics card decides which thread comes first, every time anew. A `double` has about 16 digits; 2.5e-15 relative means the last one or two of them differ, all others are equal. None of the results is more wrong than the other. With `Atomic.Add` a bit-identical sum can not be reached, and it is not needed: `MS_Sum` gives the error for a threshold ( "is the network good enough?" ), it is not part of the learning calculation.

For the comparison of the variants with their model there is now a console program ( outside the package ): it replaces the class names of the variant in a copy, compares line by line without white space and reports every difference that is not in a list of intended differences ( device, synchronization, `Dispose( )`, kernels ). Ten pairs: 'FFN', 'Matrix', 'DataNet', 'FFN_Window' and its XAML, each against the ILGPU and the DX variant.

| Case | Result |
|-|-|
| package 1.11.8 against its own list | 2819 differences, none new, none gone |
| counter-check: a comment of 'FFN_ILGPU' changed in a copy | the changed line, as removed and as added |
| counter-check: the block size 4096 of 'FFN_DX_Window' changed in a copy | the two lines of 4096 gone from the list |

All tests of the console program of 1.11.8 ran again, also on the RTX: 73 of 73.

Not covered: the windows were not clicked, the way over Excel, the Intel Arc.

#### `AddMatrix_target` removed ( package 1.11.10, 24.12.2026 )

`MatrixILGPU.AddMatrix_target` was left over from an earlier change: since 1.11.1 `AddMatrix( m1, m2, target )` does the work under the name of 'Matrix' and 'MatrixDX', and `AddMatrix_target` only called it. No other class of the package used it; a program that still calls it takes `AddMatrix( m1, m2, target )` instead.

Not covered: the windows were not clicked, the way over Excel.

#### The windows clicked ( measured 25.12.2026 with package 1.11.10 )

The demo of commit `34f0022` was clicked with UI automation by a test program outside the package, on a NVIDIA RTX 5060 Ti. The window of 'FFN_ILGPU' ran on CUDA, the window of 'FFN_DX' on DirectX 12 in `double`. One run, 0 deviations, 106 s:

| Case | Result |
|-|-|
| all three windows: topology 2-4-1, 2-40-20-10-1, again 2-4-1 | "epochs" 250, 2500, 250 |
| counter-check: "epochs" set to 77, then the invalid topology "2, x" | "epochs" stays 77 |
| all three windows: "train" with 250 epochs | "done" after 0.6 s ( 'FFN' ), 2.6 s ( 'FFN_ILGPU' ), 6.6 s ( 'FFN_DX' ); the network file of the window written |
| X on each window | the window is gone |
| two 'FFN_Window' | titles "FFN.network" and "FFN_2.network" |
| both in the automatic training | the output of both changes within 0.5 s |
| X on the first window | it is gone, the program lives, the second one learns on |
| a new 'FFN_Window' | gets "FFN.network" again |
| network files of the two windows | both written ( 7766 B and 10553 B ) |
| X on the main window | the program ends, exit code 0 |

The times of "train" are from this run. Two earlier runs of the same demo stopped later in the test itself ( see below ) and gave 1.9 s for 'FFN_ILGPU' and 6.5 s and 13.6 s for 'FFN_DX'.

"epochs" can be written only after "init" and a data set: before that the window locks the field. While two windows trained automatically, UI automation found the output field only after up to 12 s or not at all, so the test looks it up before the start. The window itself answered every message within 10 ms all the time.

Not covered: the way over Excel, the Intel Arc, the automatic training with a block size.

#### The temperature of the sigmoid ( package 1.14.3, 27.12.2026 )

Measured from 26.12.2026 to 27.12.2026 on a NVIDIA RTX 5060 Ti, the ILGPU classes also on the CPU accelerator, the DX classes also on WARP. Every step was compared with a build of the state before.

| Case | Result |
|-|-|
| the three matrix classes without T, all six forms of `ToSigmoid` and `DeriveSigmoid`, 420 values against the build before | 0 differences, files hash-equal ( counter-check: GPU against CPU 108 of 210 values different, so the comparison sees differences ) |
| 'Matrix' with T = 0.5 and 2 | bit for bit like the formula |
| 'MatrixILGPU' with T = 0.5 and 2 | on the CPU accelerator bit for bit; on the RTX the sigmoid up to 2.2e-16 off ( the card's own `exp`, the same with T = 1 and before ), the derivative bit for bit |
| 'MatrixDX' with T = 0.5 and 2 | the shader divides correctly rounded ( `ToSigmoid( T )` on x is bit-equal to `ToSigmoid( )` on x / T ); against `Math.Exp` one value 6.8e-21 off ( own `ExpDouble` ), the derivative bit for bit |
| the three networks without T, all six ways ( `Predict`, `PredictBlock`, `Predict_LocalData`, `Train`, `Train_LocalData`, `TrainBlock` ), 195 lines against the build before | 0 differences on every device, hash-equal; 'FFN_DX' on the RTX and on WARP also bit-equal to each other; counter-check with a network T = 0.5: 195 of 195 lines different |
| network files | an old file loads with T = 1; a new file is the old one plus 8 bytes ( T ), the front byte-equal; the package before reads a new file and calculates line for line the same; T = 0.5 saved and loaded |
| invalid T: 0, -0, -1, NaN, ±∞ | refused in the property and the constructor ( `ArgumentOutOfRangeException` ); a file with T = 0 or NaN throws on loading, the loaded network stays as it was |
| `Predict` and `Train` with T = 1, 0.5, 2 against an own calculation | 'FFN' bit for bit ( 20 resp. 10 steps with weights and bias ), 'FFN_ILGPU' and 'FFN_DX' at most 2.2e-16 off on the GPU, bit for bit on the CPU accelerator |
| the field in the three windows ( not shown, measured with Measure / Arrange, the buttons called like a click ) | 31 of 31 in each window: no overlap with the text above and the separator below; "0,5", "0.5" read, empty, 0, -1, "abc", NaN, 1e400 keep the last valid number; "initialize network" takes T, "save" and "load" keep it, the field shows the loaded T; locked with "initialize network", also in the automatic training. Counter-check: a copy whose "initialize network" ignores the field fails in 4 cases |

Not covered: the windows clicked with T ( planned for the night ), the Intel Arc.

#### Not covered

- A real GPU. The comparison 'FFN' against 'FFN_ILGPU' is ready as a test, but it was not run on a graphics card with this package. Measured before on a NVIDIA RTX 5060 Ti with a copy that had `EnableAlgorithms( )`: it runs, `Predict` differs from 'FFN' by less than 5e-14 ( not bit-identical ), 200 epochs 3.4 s ( 2-4-1 ) and 5.5 s ( 2-10-8-1 ). **Update 18.12.2026 ( measured with package 1.5.15 ):** on a NVIDIA RTX 5060 Ti ( CUDA ) "Auto" takes the RTX; `Predict` differs from 'FFN' by at most 5.7e-14 ( 2-4-1 ) and 4.3e-14 ( 2-10-8-1 ), the weights by at most 2.4e-15, a counter-check with one pattern more shows a clear difference; 200 epochs 3.0 s ( 2-4-1 ) and 2.8 s ( 2-10-8-1 ), one run each. On an Intel Arc B570 ( OpenCL ) "Auto" takes the Arc ( `gpuNumber` 0 ); the error per pattern differs by at most 9.4e-16, `Predict` by at most 1.2e-13, not growing over 200 epochs; per epoch 11.8 ms ( 2-4-1 ), 12.3 ms ( 2-10-8-1 ), 16.0 ms ( 2-200-200-1 ) against 0.11 / 0.09 / 10.1 ms of 'FFN'. On both graphics cards not bit-identical, but equal to the rounding of `double`.
- Closing the 'FFN_ILGPU_Window' during the automatic training: the window closes without a crash, but the training thread goes on in the background. Freeing the network there ( `Dispose` ) crashed while the thread still worked, so the window does not do it. **Update 17.12.2026 ( package 1.5.5 ):** the training now ends after the running generation ( table "The windows" ); the window still does not free the network. **Update 17.12.2026 ( package 1.5.8 ):** the window frees it now, after the running work ( table "Several devices" ).
- `Fit` with its random order and `Fit_LocalData` in the comparison.
- Loading Excel data and the abort paths in the 'FFN_ILGPU_Window'. **Update 17.12.2026 ( package 1.5.12 ):** measured with a file name given in a copy ( table "The windows after a failed load" ); the real file dialog and the message box were not clicked. **Update 17.12.2026 ( package 1.5.14 ):** clicked with UI automation in both windows ( table "Messages belong to their network window" ).
- A computer whose GPU can not calculate in `double` gets an `InternalCompilerException` from the ILGPU classes, because the device is chosen without checking that. **Update 17.12.2026 ( package 1.5.6 ):** fixed with `DeviceChoice_ILGPU`, measured on this computer ( table "The device" ). Not measured: a computer with a GPU that can calculate in `double`, and which number the dedicated graphics card gets on a computer that also has an on-board GPU with `double`. **Update 17.12.2026 ( package 1.5.7 ):** "Show the ILGPU devices" in the demo lists the `gpuNumber` of each usable GPU, so this can be read on such a computer.
- Synchronize by hand on a graphics card ( package 1.5.9 ): the time, and whether a matrix freed with `Dispose( )` right after its kernel is still read by that kernel. On the CPU accelerator nothing like that happened. **Update 18.12.2026 ( measured with package 1.5.15 ):** on the Intel Arc B570 ten times `Fit`, `Train` and `Dispose` right afterwards ( 2-200-200-1 ): no error, afterwards `ObjectDisposedException`, the process memory did not grow ( about 182 MB ).
- A GPU window beside a CPU window: on this computer only CPU windows could be opened. Whether two windows on the same device ( one shared accelerator, they calculate one after the other ) learn bit-identical to a single run was not measured. After closing all windows 5 GPU buffers stay more than before ( 10 against 5 ); known are the matrices of `DataNetInit`, which only the garbage collector frees, the 5 were not assigned one by one. **Update 17.12.2026 ( package 1.5.13 ):** 'DataNetILGPU' frees these matrices now ( table "GPU buffers of 'DataNetInit'" ); the test with several windows was not run again. **Update 18.12.2026 ( measured with package 1.5.15 ):** a GPU window beside a CPU window, clicked on the RTX 5060 Ti and on the Arc B570: the titles name the device, both learn during the automatic training, X on the GPU window ends it while the CPU window learns on, no exception, no dialog. On the RTX the GPU memory of the process was 12 MB at the start, 162 MB with both windows and 148 MB afterwards, also after three more windows trained and closed.
- 'Integer_ILGPU' and 'String_ILGPU' are not read by a kernel yet; only the way to the GPU and back is tested.
- 'MatrixDX' on a real graphics card ( only WARP was measured ), its speed, a buffer of more than 2 GB, two devices in one program, a lost device ( driver reset ). **Update 18.12.2026 ( package 1.6.4 ):** the same for 'FFN_DX'; it has no window yet. **Update 18.12.2026 ( package 1.6.5 ):** 'FFN_DX_Window' is there; loading Excel data in it was not measured ( the test copy with the file name given exists only for the other two windows ). **Update 19.12.2026 ( measured with package 1.6.5 ):** on a NVIDIA RTX 5060 Ti the tests of 'MatrixDX' and 'FFN_DX' ran with 0 errors, a buffer of 2059 MB was created and calculated right, the speed is measured ( table "'MatrixDX' and 'FFN_DX' on a graphics card" ). Still not measured: buffers larger than 2059 MB, the Intel Arc, two devices in one program, a lost device, the 'FFN_DX_Window' on a graphics card and loading Excel data in it.
- `FitBlock` in the windows: the demo still learns with `Fit`. `FitBlock` was measured only through the test, on the RTX 5060 Ti and the CPU; not on the Intel Arc or WARP, and the learning quality only with 'FFN'. **Update 19.12.2026 ( package 1.7.4 ):** the windows have the block size field ( chapter 3 ); built and the code of "train" and the automatic training read, but the windows were not clicked with a block size. **Update 20.12.2026 ( package 1.8.1 ):** clicked with UI automation, "train" with three block sizes in all three windows ( "The block size list in the windows" ); the automatic training with a block size was not clicked.
- The views of the value chart ( package 1.8.2 ) in 'FFN_ILGPU_Window' and 'FFN_DX_Window'; the real right click and turning the 3D surface with the mouse.
- Why a block costs 'FFN_DX' about 10 to 15 ms also when it is small: not measured step by step. Suspected are the rows of learning rates and bias, which are copied per block over the CPU-side. **Update 19.12.2026 ( package 1.7.4 ):** measured step by step and fixed ( "Learning in blocks faster" ). Still open: why 'FFN_DX' scatters up to 5 times between two runs of the same build.
- Whether GPU memory stays occupied without `Dispose( )`: on the CPU accelerator the garbage collector freed it ( 200 matrices 500x500, 381 MB GPU-side: afterwards -1 to +8 MB more process memory, with and without `Dispose` alike, two runs ), on a graphics card it was not measured.
- The temperature ( package 1.14.3 ): the windows were not clicked with a T, the Intel Arc was not measured, and the measurements of chapter 6 use only the chain equations.
- The installer ( package 1.14.5 ): its content was checked by unpacking, but it was not installed, upgraded or removed on a computer, and the start menu entry was not clicked.

#### Test history

| Date | Commit | What |
|-|-|-|
| 15.12.2026 | `ef81f58` | learning loop, data checks and `Predict` of 'FFN_ILGPU', `Multiply` and `MS_Sum`, saving and loading, constant feature |
| 15.12.2026 | `1a1fc09` | `SetLearningRate` in both networks |
| 15.12.2026 | `6e02b22` | automatic training starts, "stop", locked buttons, errors in the thread |
| 15.12.2026 | `f9688c8` | loading gives the buttons free, start network 2,2,1, display of the epochs, input fields |
| 15.12.2026 | `feb0ba2` | saving via a temporary file |
| 15.12.2026 | `ba7bff0` | one shared ILGPU context |
| 16.12.2026 | `6d7fda1` | 'FFN_ILGPU_Window' and its menu item |
| 16.12.2026 | `e5cdd15` | an abort shows red in the status bar |
| 16.12.2026 | `9936be4` | automatic training checks like "train", build without warnings |
| 16.12.2026 | `9ab8b55` | comparison 'FFN' against 'FFN_ILGPU': bit-identical |
| 16.12.2026 | `6496fc0` | `Predict_LocalData`, `ToString`, `Print`, `ArrayToString` in 'FFN_ILGPU' |
| 17.12.2026 | `4e823a1` | 'Double_ILGPU', 'Integer_ILGPU', 'String_ILGPU', `MS_Sum` on the GPU, `Dispose` for all four classes |
| 17.12.2026 | `303c733` | `Dispose` for 'FFN_ILGPU', no growing GPU memory, `EnableAlgorithms( )` |
| 17.12.2026 | `99c7b6f` | `MatIl` becomes the text file `MatIl.cs.md` |
| 17.12.2026 | `07a10b7` | closing the window ends the automatic training |
| 17.12.2026 | `7a94f62` | `DeviceChoice_ILGPU`: choice of the device, only devices with `double` |
| 17.12.2026 | `8bf5b23` | menu "Data / ILGPU device" in the demo, "Show the ILGPU devices" marks devices without `double` and lists the `gpuNumber` |
| 17.12.2026 | `d7f13d3` | one accelerator per device, several 'FFN_ILGPU_Window' on their own device, X ends the window and frees its network |
| 17.12.2026 | `e6a99ec` | no `accelerator.Synchronize( )` after each kernel, the CPU-side is synchronized by hand |
| 17.12.2026 | `976ad24` | 'FFN.LoadDataFromExcel' does not write `System.Double[]` to the console per row any more ( a debugging fragment ); measured with an Excel file of 21 rows: 21 lines before, none after, the same data loaded, Excel ended |
| 17.12.2026 | `f09d475` | loading from Excel checks the number of columns in both networks |
| 17.12.2026 | `0869548` | README: edge cases of loading from Excel measured |
| 17.12.2026 | `320909c` | windows: a failed load locks "train" and "predict", "parabola" unchecks the loaded data, "train" ends with the program |
| 17.12.2026 | `1222c5d` | 'DataNetILGPU' keeps the matrix of its last 'DataNetInit' and frees it before the next one and with the network: no GPU buffers left after "train" |
| 17.12.2026 | `531deb2` | message boxes and file dialogs belong to their network window, loading from Excel shows one message; clicked with UI automation |
| 17.12.2026 | `7d549d1` | README: the same clicked with the main window in front |
| 17.12.2026 | `9aa5a9e` | README checked for the release: version numbers in the toolbox, order of the tables |
| 17.12.2026 | `e3daf66` | package 1.5.15: copyright in the package and in the license file, spelling of title and README |
| 18.12.2026 | `6498d02` | package 1.6.0: the author's license header ( Copyright 2024-2026 ) in all source files instead of the ASF header, donation text, "repository" instead of "homesite" |
| 18.12.2026 | `d6cccb1` | 'MatrixDX' on DirectX 12 with 'AcceleratorDX', 'DeviceChoice_DX' and the kernels in HLSL: bit-identical to 'Matrix' on WARP |
| 18.12.2026 | `db15212` | `ToArray( matrix, target )` of 'Matrix' and 'MatrixILGPU' fills the target |
| 18.12.2026 | `09137d0` | README: chapter 4 'FFN_DX', 'MatrixDX' in the toolbox and in the appendix |
| 18.12.2026 | `3d19687` | package 1.6.3: 'MatrixDX' alone usable: finalizer, `Multiply` flat without size limit, uploads limited to 256 MB |
| 18.12.2026 | `275763c` | package 1.6.4: 'FFN_DX' and 'DataNetDX', the twins of 'FFN_ILGPU' and 'DataNetILGPU' on 'MatrixDX'; README: the matrix classes as a mathematical library of their own |
| 18.12.2026 | `347e8e9` | README: the comparison 'FFN_DX' with a third run, built from `275763c` ( 0 errors ) |
| 18.12.2026 | `197c8e4` | package 1.6.5: 'FFN_DX_Window' and its three menu items |
| 18.12.2026 | `43f5f3f` | README: 'FFN_DX_Window' measured again, built from `197c8e4` |
| 19.12.2026 | `8282145` | README: 'MatrixDX' and 'FFN_DX' measured on a NVIDIA RTX 5060 Ti, a block of x for all three networks, built from `43f5f3f`; `MatrixFFN-Architektur.md` brought to package 1.6.5 |
| 19.12.2026 | `4944f2e` | package 1.7.0: the zero-matrix of 'MatrixILGPU' is set on the GPU instead of uploaded |
| 19.12.2026 | `236d790` | README: package 1.7.0 measured, built from `4944f2e` |
| 19.12.2026 | `b57ad3a` | package 1.7.1: `PredictBlock` in 'FFN_ILGPU' |
| 19.12.2026 | `fcc0c55` | README: `PredictBlock` measured, built from `b57ad3a`, with a broken copy as counter-check |
| 19.12.2026 | `c9ff3d4` | package 1.7.2: `PredictBlock` in 'FFN' and 'FFN_DX' |
| 19.12.2026 | `3621c05` | README: `PredictBlock` of all three networks measured, built from `c9ff3d4`, with a broken copy as counter-check |
| 19.12.2026 | `c136d30` | package 1.7.3: `FitBlock` and `TrainBlock` in all three networks ( live or batch learning ) |
| 19.12.2026 | `24044a0` | README: `FitBlock` measured, built from `c136d30`, with eleven broken copies; block sizes for speed and learning quality |
| 19.12.2026 | `32141b5` | package 1.7.4: rates uploaded once, bias not downloaded again when current ( 'FFN_ILGPU', 'FFN_DX' ); block size field in the three windows |
| 19.12.2026 | `0844b2c` | README: package 1.7.4 measured, built from `32141b5`, with four broken copies; all block sizes, charts drawn with PowerPoint |
| 19.12.2026 | `2e216e3` | README: chain equations ( 22 Excel data sets ) loaded and learned with package 1.7.4, built from `0844b2c`; all three networks equal |
| 20.12.2026 | `a4d6358` | package 1.8.1: block size list in the three windows, starting with 1; the zoom windows do not take the focus; README: small block sizes, the windows clicked, chain equations between the integers and with hidden layers per factor x. Package 1.8.2: views of the value chart for more inputs ( right mouse button ), clicked, with a broken copy as counter-check |
| 24.12.2026 | `c791fd1` | package 1.11.1: the variants compared with their model, what was found corrected in all of them ( "The variants against their model" ); package 1.11.2: `FFN.Train` writes into its matrices |
| 24.12.2026 | `5836988` | package 1.11.3: the change of 1.11.2 taken back |
| 24.12.2026 | `3b07f09` | README: notes of the day moved from the start into the appendix ( "The variants against their model" ) |
| 24.12.2026 | `1b2fb95` | README: the first chapter as plain text, each network with its own window class |
| 24.12.2026 | `e2725a0` | package 1.11.6: several 'FFN_Window' in the demo, each with its own network ( "Several 'FFN_Window'", not clicked ) |
| 24.12.2026 | `c702160` | package 1.11.7: names and texts of the variants as in their model |
| 24.12.2026 | `5fdbd36` | package 1.11.8: the variants in the form of their model, `InitLocalData` tested ( "The variants in the form of their model" ) |
| 24.12.2026 | `b9dd26c` | package 1.11.9: `MS_Sum` of the three matrix classes measured on a graphics card, the variants checked against their model by a program ( the commit message lists the files of `5fdbd36` by mistake ) |
| 24.12.2026 | `34f0022` | package 1.11.10: `AddMatrix_target` removed; the windows of this commit clicked on 25.12.2026 ( "The windows clicked", 0 deviations ) |
| 25.12.2026 | `342fdbf` | package 1.12.0: README with the clicked windows, no code changed |
| 27.12.2026 | `cb81de4` | package 1.14.3: temperature T of the sigmoid in the three matrix classes, the three networks and the three windows, default 1 |
| 27.12.2026 | `fe0dcc9` | package 1.14.4: `dxc.exe` of the highest installed Windows SDK; README: chapter 6 |
| 27.12.2026 | `04203ec` | package 1.14.5: installer project `Setup/MatrixFFN.Setup` ( WiX 7 ); `MatrixFFN-1.14.5.msi` built from this commit in an empty folder, `MatrixFFN.exe`, `MatrixFFN.dll` and the MSI signed, unpacked with `msiexec /a`: 12 files equal to the build output, both with `+04203ec`; SHA-256 `37C6A7C18BA462C5506E02AFAE0AB718915CD1B066B8707441737399C9AA48FF`; attached to the release `v1.14.5` ( tag on this commit ), downloaded from there: the same SHA-256, signature valid |
| 27.12.2026 | `4229fbb` | the MSI in the folder `Installer` of the repository; removed again with package 1.14.6, the MSI is only on the release |
