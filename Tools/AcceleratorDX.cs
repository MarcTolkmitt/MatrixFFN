/* ====================================================================
   Copyright 2024-2026 Marc Tolkmitt

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
==================================================================== */

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;

namespace MatrixFFN.Tools
{
    /// <summary>
    /// One adapter of DXGI ( graphics card or WARP ) with its name and
    /// whether Direct3D 12 calculates there in 'double'.
    /// </summary>
    public sealed class AdapterDX
    {
        /// <summary>
        /// name of the adapter ( DXGI description )
        /// </summary>
        public readonly string name;
        /// <summary>
        /// WARP, the software device of Windows
        /// </summary>
        public readonly bool isWarp;
        /// <summary>
        /// Direct3D 12 'DoublePrecisionFloatShaderOps': the kernels of 'MatrixDX' run here
        /// </summary>
        public readonly bool hasDouble;
        /// <summary>
        /// the DXGI adapter ( COM ), kept until the program ends
        /// </summary>
        internal readonly IntPtr pointer;

        internal AdapterDX( string inName, bool inIsWarp, bool inHasDouble, IntPtr inPointer )
        {
            name = inName;
            isWarp = inIsWarp;
            hasDouble = inHasDouble;
            pointer = inPointer;

        }   // end: AdapterDX ( constructor )

        /// <summary>
        /// name, kind and 'double'
        /// </summary>
        /// <returns>e.g. "Microsoft Basic Render Driver ( WARP, double )"</returns>
        override
        public string ToString( )
        {
            return ( $"{name} ( {( isWarp ? "WARP" : "graphics card" )}, {( hasDouble ? "double" : "no double" )} )" );

        }   // end: ToString

    }   // end: class AdapterDX

    /// <summary>
    /// One buffer of 'double' in the memory of the device ( default heap, UAV ).
    /// Only 'AcceleratorDX' handles it.
    /// </summary>
    internal sealed class BufferDX
    {
        internal IntPtr resource;
        internal ulong address;
        internal int count;
        internal int state;
        internal bool inList;
        internal bool freed;

    }   // end: class BufferDX

    /// <summary>
    /// The Direct3D 12 side of the DirectX classes ( 'MatrixDX' ), the twin of
    /// the ILGPU 'Accelerator': one device, one queue, one command list.
    /// <para>The kernels ( 'MatrixDX.hlsl', compiled to DXIL at build time ) are
    /// recorded into the command list and run together at the next
    /// synchronization ( 'MatrixDX.SynchronizeCPU', 'MS_Sum', 'Synchronize' ):
    /// no waiting after every kernel. Every buffer goes back to the state
    /// 'COMMON' after the execution, so the states are tracked per list.</para>
    /// <para>One 'AcceleratorDX' per adapter, created at the first use and kept
    /// until the program ends ( like the ILGPU 'Accelerator' in 'MatrixILGPU' ).
    /// All calls are guarded by a lock: several threads may use it.</para>
    /// <para>Direct3D 12 is called directly over its COM-interfaces ( function
    /// pointers in the vtables, places counted in 'd3d12.h' of SDK 10.0.26100 ),
    /// so no further package is needed.</para>
    /// </summary>
    public sealed unsafe class AcceleratorDX
    {
        /// <summary>
        /// created on: 18.12.26
        /// last edit: 18.12.26
        /// </summary>
        public static readonly Version version = new("0.1.1");

        // ---------------------------------------------     places in the vtables ( d3d12.h, dxgi1_4.h, SDK 10.0.26100 )
        const int DeviceCreateCommandQueue = 8, DeviceCreateCommandAllocator = 9, DeviceCreateComputePipelineState = 11, DeviceCreateCommandList = 12;
        const int DeviceCheckFeatureSupport = 13, DeviceCreateRootSignature = 16, DeviceCreateCommittedResource = 27, DeviceCreateFence = 36, DeviceGetDeviceRemovedReason = 37;
        const int QueueExecuteCommandLists = 10, QueueSignal = 14, AllocatorReset = 8;
        const int ListClose = 9, ListReset = 10, ListDispatch = 14, ListCopyBufferRegion = 15, ListSetPipelineState = 25, ListResourceBarrier = 26;
        const int ListSetComputeRootSignature = 29, ListSetComputeRoot32BitConstant = 33, ListSetComputeRootUnorderedAccessView = 41;
        const int FenceSetEventOnCompletion = 9, ResourceMap = 8, ResourceUnmap = 9, ResourceGetGPUVirtualAddress = 11;
        const int FactoryEnumAdapters1 = 12, FactoryEnumWarpAdapter = 27, AdapterGetDesc1 = 10;

        // ---------------------------------------------     states of a resource
        const int StateCommon = 0, StateUav = 8, StateCopyDest = 0x400, StateCopySource = 0x800, StateGenericRead = 0xAC3;

        /// <summary>
        /// after so many recorded commands the list runs without being asked
        /// </summary>
        const int maxCommands = 2048;
        /// <summary>
        /// after so many bytes in upload buffers the list runs without being asked
        /// ( they are released only after the execution; measured 18.12.26: 300 uploads
        /// of [ 500, 500 ] held 417 MB until the next reading )
        /// </summary>
        const long maxUploadBytes = 256L * 1024 * 1024;

        static readonly Guid IID_Device = new Guid( "189819f1-1db6-4b57-be54-1821339b85f7" );
        static readonly Guid IID_Queue = new Guid( "0ec870a6-5d7e-4c22-8cfc-5baae07616ed" );
        static readonly Guid IID_Allocator = new Guid( "6102dee4-af59-4b09-b999-b44d73f09b24" );
        static readonly Guid IID_List = new Guid( "5b160d0f-ac1b-4185-8ba8-b3ae42a5a455" );
        static readonly Guid IID_Fence = new Guid( "0a753dcf-c4d8-4b91-adf6-be5a60d95a76" );
        static readonly Guid IID_Resource = new Guid( "696442be-a72e-4059-bc79-5b5c98040fad" );
        static readonly Guid IID_Pso = new Guid( "765a30f3-f624-4c6f-a828-ace948622445" );
        static readonly Guid IID_RootSignature = new Guid( "c54a6b66-72df-4ee8-8be5-a946a1429214" );
        static readonly Guid IID_Factory4 = new Guid( "1bc6ea02-ef36-464f-bf0c-21ca39e5168a" );
        static readonly Guid IID_Adapter1 = new Guid( "29038f61-3839-4626-91fd-086879011a05" );

        [StructLayout( LayoutKind.Sequential )]
        struct HeapProperties { public int Type; public int CpuPageProperty; public int MemoryPoolPreference; public uint CreationNodeMask; public uint VisibleNodeMask; }

        [StructLayout( LayoutKind.Sequential )]
        struct ResourceDesc { public int Dimension; public ulong Alignment; public ulong Width; public uint Height; public ushort DepthOrArraySize; public ushort MipLevels; public int Format; public uint SampleCount; public uint SampleQuality; public int Layout; public int Flags; }

        [StructLayout( LayoutKind.Sequential )]
        struct QueueDesc { public int Type; public int Priority; public int Flags; public uint NodeMask; }

        [StructLayout( LayoutKind.Sequential )]
        struct ComputePsoDesc { public IntPtr RootSignature; public IntPtr Code; public nuint CodeSize; public uint NodeMask; public IntPtr Cached; public nuint CachedSize; public int Flags; }

        [StructLayout( LayoutKind.Sequential )]
        struct Barrier { public int Type; public int Flags; public IntPtr Resource; public uint Subresource; public int Before; public int After; }

        [StructLayout( LayoutKind.Sequential )]
        struct Range { public nuint Begin; public nuint End; }

        [DllImport( "d3d12.dll" )]
        static extern int D3D12CreateDevice( IntPtr adapter, int minimumLevel, Guid* riid, IntPtr* device );

        [DllImport( "dxgi.dll" )]
        static extern int CreateDXGIFactory1( Guid* riid, IntPtr* factory );

        // ---------------------------------------------     the adapters

        static List<AdapterDX>? adapters;
        static readonly object adapterLock = new( );

        /// <summary>
        /// All adapters of this computer: the graphics cards in the order of DXGI,
        /// WARP as the last one. Found once and kept until the program ends.
        /// </summary>
        /// <returns>the list of the adapters</returns>
        public static IReadOnlyList<AdapterDX> Adapters( )
        {
            lock ( adapterLock )
            {
                if ( adapters != null )
                    return ( adapters );
                List<AdapterDX> found = new List<AdapterDX>( );
                IntPtr factory = IntPtr.Zero;
                Guid g = IID_Factory4;
                Check( "CreateDXGIFactory1", CreateDXGIFactory1( &g, &factory ) );
                try
                {
                    for ( uint number = 0; number < 64; number++ )
                    {   // graphics cards
                        IntPtr adapter = IntPtr.Zero;
                        if ( ( ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, IntPtr*, int> )F( factory, FactoryEnumAdapters1 ) )( factory, number, &adapter ) < 0 )
                            break;
                        ( string name, uint flags ) = Describe( adapter );
                        if ( ( flags & 2 ) != 0 )
                        {   // software adapter: comes as WARP
                            Release( adapter );
                            continue;

                        }   // end: software adapter
                        found.Add( new AdapterDX( name, false, HasDouble( adapter ), adapter ) );

                    }   // end: graphics cards
                    IntPtr warp = IntPtr.Zero;
                    g = IID_Adapter1;
                    if ( ( ( delegate* unmanaged[ Stdcall ]<IntPtr, Guid*, IntPtr*, int> )F( factory, FactoryEnumWarpAdapter ) )( factory, &g, &warp ) >= 0 )
                        found.Add( new AdapterDX( Describe( warp ).Item1, true, HasDouble( warp ), warp ) );

                }
                finally
                {
                    Release( factory );
                }
                adapters = found;
                return ( adapters );

            }

        }   // end: Adapters

        /// <summary>
        /// creates a device on the adapter for a moment and asks for 'double'
        /// </summary>
        static bool HasDouble( IntPtr adapter )
        {
            IntPtr device = IntPtr.Zero;
            Guid g = IID_Device;
            if ( D3D12CreateDevice( adapter, 0xb000, &g, &device ) < 0 )
                return ( false );
            try
            {
                byte* answer = stackalloc byte[ 60 ];   // D3D12_FEATURE_DATA_D3D12_OPTIONS, first field 'DoublePrecisionFloatShaderOps'
                if ( ( ( delegate* unmanaged[ Stdcall ]<IntPtr, int, void*, uint, int> )F( device, DeviceCheckFeatureSupport ) )( device, 0, answer, 60 ) < 0 )
                    return ( false );
                return ( *( int* )answer != 0 );

            }
            finally
            {
                Release( device );
            }

        }   // end: HasDouble

        static ( string, uint ) Describe( IntPtr adapter )
        {
            byte* desc = stackalloc byte[ 512 ];   // DXGI_ADAPTER_DESC1: name at 0, flags at 304
            Check( "GetDesc1", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, byte*, int> )F( adapter, AdapterGetDesc1 ) )( adapter, desc ) );
            return ( new string( ( char* )desc ).TrimEnd( ), *( uint* )( desc + 304 ) );

        }   // end: Describe

        // ---------------------------------------------     the accelerator

        /// <summary>
        /// the adapter this 'AcceleratorDX' runs on
        /// </summary>
        public readonly AdapterDX adapter;
        /// <summary>
        /// name of the adapter
        /// </summary>
        public string Name
        {
            get { return ( adapter.name ); }

        }   // end: Name

        readonly object gate = new( );
        readonly IntPtr device, queue, allocator, list, fence;
        ulong fenceValue;
        bool open;
        int commands;
        /// <summary>
        /// bytes in the upload buffers of the open list
        /// </summary>
        long uploadBytes;
        IntPtr rootSignature;
        readonly Dictionary<string, IntPtr> pipelines = new( );
        string currentPipeline = "";
        /// <summary>
        /// buffers used in the open list ( their state goes back to 'COMMON' after the execution )
        /// </summary>
        readonly List<BufferDX> inList = new( );
        /// <summary>
        /// resources to release after the execution ( upload buffers, freed buffers )
        /// </summary>
        readonly List<IntPtr> releaseLater = new( );

        /// <summary>
        /// Creates device, queue, allocator, command list and fence on the adapter.
        /// Use 'MatrixDX.GetAccelerator' ( one per adapter ).
        /// </summary>
        /// <param name="onAdapter">the adapter, it must calculate in 'double'</param>
        internal AcceleratorDX( AdapterDX onAdapter )
        {
            if ( !onAdapter.hasDouble )
                throw new InvalidOperationException(
                    $"AcceleratorDX: the adapter '{onAdapter.name}' can not calculate in 'double', Abort!" );
            adapter = onAdapter;
            IntPtr neu = IntPtr.Zero;
            Guid g = IID_Device;
            Check( "D3D12CreateDevice", D3D12CreateDevice( adapter.pointer, 0xb000, &g, &neu ) );
            device = neu;
            QueueDesc qd = new QueueDesc { Type = 2 };   // compute
            g = IID_Queue;
            neu = IntPtr.Zero;
            Check( "CreateCommandQueue", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, QueueDesc*, Guid*, IntPtr*, int> )F( device, DeviceCreateCommandQueue ) )( device, &qd, &g, &neu ) );
            queue = neu;
            g = IID_Allocator;
            neu = IntPtr.Zero;
            Check( "CreateCommandAllocator", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, int, Guid*, IntPtr*, int> )F( device, DeviceCreateCommandAllocator ) )( device, 2, &g, &neu ) );
            allocator = neu;
            g = IID_List;
            neu = IntPtr.Zero;
            Check( "CreateCommandList", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, int, IntPtr, IntPtr, Guid*, IntPtr*, int> )F( device, DeviceCreateCommandList ) )( device, 0, 2, allocator, IntPtr.Zero, &g, &neu ) );
            list = neu;
            g = IID_Fence;
            neu = IntPtr.Zero;
            Check( "CreateFence", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, ulong, int, Guid*, IntPtr*, int> )F( device, DeviceCreateFence ) )( device, 0, 0, &g, &neu ) );
            fence = neu;
            // a new list is open: close it, 'Open' resets it before the first command
            Check( "Close", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, int> )F( list, ListClose ) )( list ) );

        }   // end: AcceleratorDX ( constructor )

        // ---------------------------------------------     buffers

        /// <summary>
        /// a buffer for 'count' doubles on the device, filled with 0
        /// ( committed resources start with zeros )
        /// </summary>
        internal BufferDX Allocate( int count )
        {
            lock ( gate )
            {
                IntPtr resource = CreateBuffer( 1, Math.Max( count, 1 ), 4, StateCommon );
                return ( new BufferDX
                {
                    resource = resource,
                    address = ( ( delegate* unmanaged[ Stdcall ]<IntPtr, ulong> )F( resource, ResourceGetGPUVirtualAddress ) )( resource ),
                    count = count,
                    state = StateCommon
                } );

            }

        }   // end: Allocate

        /// <summary>
        /// frees the buffer; still used in the open list: after its execution
        /// </summary>
        internal void Free( BufferDX buffer )
        {
            lock ( gate )
            {
                if ( buffer.freed )
                    return;
                buffer.freed = true;
                if ( buffer.inList )
                    releaseLater.Add( buffer.resource );
                else
                    Release( buffer.resource );
                buffer.resource = IntPtr.Zero;

            }

        }   // end: Free

        /// <summary>
        /// Records the copy of 'values' into the buffer ( through an upload buffer ),
        /// no waiting.
        /// </summary>
        internal void Upload( BufferDX target, ReadOnlySpan<double> values )
        {
            if ( values.Length != target.count )
                throw new ArgumentException(
                    $"AcceleratorDX.Upload: {values.Length} values for a buffer of {target.count}, Abort!" );
            if ( values.Length == 0 )
                return;
            lock ( gate )
            {
                IntPtr upload = CreateBuffer( 2, values.Length, 0, StateGenericRead );
                releaseLater.Add( upload );
                void* mapped;
                Range none = new Range( );
                Check( "Map ( upload )", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, Range*, void**, int> )F( upload, ResourceMap ) )( upload, 0, &none, &mapped ) );
                values.CopyTo( new Span<double>( mapped, values.Length ) );
                ( ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, Range*, void> )F( upload, ResourceUnmap ) )( upload, 0, null );
                Open( );
                Transition( target, StateCopyDest );
                ( ( delegate* unmanaged[ Stdcall ]<IntPtr, IntPtr, ulong, IntPtr, ulong, ulong, void> )F( list, ListCopyBufferRegion ) )(
                    list, target.resource, 0, upload, 0, ( ulong )values.Length * 8 );
                uploadBytes += ( long )values.Length * 8;
                Counted( );
                if ( uploadBytes >= maxUploadBytes )
                    Flush( );

            }

        }   // end: Upload

        /// <summary>
        /// Runs all recorded commands and copies the buffer into 'values' ( waits ).
        /// </summary>
        internal void Download( BufferDX source, Span<double> values )
        {
            if ( values.Length != source.count )
                throw new ArgumentException(
                    $"AcceleratorDX.Download: {values.Length} values for a buffer of {source.count}, Abort!" );
            lock ( gate )
            {
                if ( values.Length == 0 )
                {   // nothing to fetch, but everything recorded has to run
                    Flush( );
                    return;

                }   // end: nothing to fetch
                IntPtr readback = CreateBuffer( 3, values.Length, 0, StateCopyDest );
                try
                {
                    Open( );
                    Transition( source, StateCopySource );
                    ( ( delegate* unmanaged[ Stdcall ]<IntPtr, IntPtr, ulong, IntPtr, ulong, ulong, void> )F( list, ListCopyBufferRegion ) )(
                        list, readback, 0, source.resource, 0, ( ulong )values.Length * 8 );
                    Flush( );
                    void* mapped;
                    Range none = new Range( );
                    Check( "Map ( readback )", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, Range*, void**, int> )F( readback, ResourceMap ) )( readback, 0, null, &mapped ) );
                    new ReadOnlySpan<double>( mapped, values.Length ).CopyTo( values );
                    ( ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, Range*, void> )F( readback, ResourceUnmap ) )( readback, 0, &none );

                }
                finally
                {
                    Release( readback );
                }

            }

        }   // end: Download

        // ---------------------------------------------     kernels

        /// <summary>
        /// Records one kernel of 'MatrixDX.hlsl' with its constants and buffers
        /// ( u0 = a, u1 = b or a, u2 = z ), followed by a UAV barrier; no waiting.
        /// </summary>
        internal void Dispatch( string kernel, uint count, uint sizeX, uint sizeY, uint edge, double value,
            BufferDX a, BufferDX? b, BufferDX z, uint groupsX, uint groupsY )
        {
            if ( ( groupsX == 0 ) || ( groupsY == 0 ) )
                return;
            lock ( gate )
            {
                IntPtr pso = Pipeline( kernel );
                Open( );
                BufferDX bb = b ?? a;
                Transition( a, StateUav );
                Transition( bb, StateUav );
                Transition( z, StateUav );
                if ( currentPipeline != kernel )
                {   // pipeline and root signature
                    ( ( delegate* unmanaged[ Stdcall ]<IntPtr, IntPtr, void> )F( list, ListSetPipelineState ) )( list, pso );
                    ( ( delegate* unmanaged[ Stdcall ]<IntPtr, IntPtr, void> )F( list, ListSetComputeRootSignature ) )( list, rootSignature );
                    currentPipeline = kernel;

                }   // end: pipeline and root signature
                ulong bits = BitConverter.DoubleToUInt64Bits( value );
                uint* constants = stackalloc uint[ 6 ];
                constants[ 0 ] = count;
                constants[ 1 ] = sizeX;
                constants[ 2 ] = sizeY;
                constants[ 3 ] = edge;
                constants[ 4 ] = ( uint )( bits & 0xFFFFFFFFUL );
                constants[ 5 ] = ( uint )( bits >> 32 );
                var constant = ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, uint, uint, void> )F( list, ListSetComputeRoot32BitConstant );
                for ( uint place = 0; place < 6; place++ )
                    constant( list, 0, constants[ place ], place );
                var uav = ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, ulong, void> )F( list, ListSetComputeRootUnorderedAccessView );
                uav( list, 1, a.address );
                uav( list, 2, bb.address );
                uav( list, 3, z.address );
                ( ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, uint, uint, void> )F( list, ListDispatch ) )( list, groupsX, groupsY, 1 );
                // the next kernel sees all writes of this one
                Barrier uavBarrier = new Barrier { Type = 2 };
                ( ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, Barrier*, void> )F( list, ListResourceBarrier ) )( list, 1, &uavBarrier );
                Counted( );

            }

        }   // end: Dispatch

        /// <summary>
        /// groups for a flat kernel with 256 threads: at most 65535 in x, the rest in y
        /// </summary>
        internal static ( uint, uint ) FlatGroups( int count )
        {
            uint groups = ( uint )( ( ( long )count + 255 ) / 256 );
            if ( groups <= 65535 )
                return ( groups, 1u );
            return ( 65535u, ( groups + 65534 ) / 65535 );

        }   // end: FlatGroups

        /// <summary>
        /// Runs all recorded commands and waits until the device is ready.
        /// </summary>
        public void Synchronize( )
        {
            lock ( gate )
                Flush( );

        }   // end: Synchronize

        // ---------------------------------------------     inside, always under 'gate'

        void Open( )
        {
            if ( open )
                return;
            Check( "Reset ( allocator )", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, int> )F( allocator, AllocatorReset ) )( allocator ) );
            Check( "Reset ( list )", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, IntPtr, IntPtr, int> )F( list, ListReset ) )( list, allocator, IntPtr.Zero ) );
            open = true;
            commands = 0;
            currentPipeline = "";

        }   // end: Open

        void Counted( )
        {
            commands++;
            if ( commands >= maxCommands )
                Flush( );

        }   // end: Counted

        void Flush( )
        {
            if ( !open )
                return;
            open = false;
            try
            {
                Check( "Close", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, int> )F( list, ListClose ) )( list ) );
                IntPtr one = list;
                ( ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, IntPtr*, void> )F( queue, QueueExecuteCommandLists ) )( queue, 1, &one );
                fenceValue++;
                Check( "Signal", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, IntPtr, ulong, int> )F( queue, QueueSignal ) )( queue, fence, fenceValue ) );
                // without an event the call returns when the fence has the value
                Check( "SetEventOnCompletion", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, ulong, IntPtr, int> )F( fence, FenceSetEventOnCompletion ) )( fence, fenceValue, IntPtr.Zero ) );
                Check( "device removed", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, int> )F( device, DeviceGetDeviceRemovedReason ) )( device ) );

            }
            finally
            {
                // after the execution every buffer is 'COMMON' again
                foreach ( BufferDX buffer in inList )
                {
                    buffer.state = StateCommon;
                    buffer.inList = false;

                }
                inList.Clear( );
                foreach ( IntPtr resource in releaseLater )
                    Release( resource );
                releaseLater.Clear( );
                uploadBytes = 0;

            }

        }   // end: Flush

        void Transition( BufferDX buffer, int state )
        {
            ObjectDisposedException.ThrowIf( buffer.freed, buffer );
            if ( !buffer.inList )
            {   // first use in this list
                buffer.inList = true;
                inList.Add( buffer );

            }   // end: first use in this list
            if ( buffer.state == state )
                return;
            Barrier barrier = new Barrier { Type = 0, Resource = buffer.resource, Subresource = 0xFFFFFFFF, Before = buffer.state, After = state };
            ( ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, Barrier*, void> )F( list, ListResourceBarrier ) )( list, 1, &barrier );
            buffer.state = state;

        }   // end: Transition

        IntPtr CreateBuffer( int heap, int count, int flags, int state )
        {
            HeapProperties properties = new HeapProperties { Type = heap };
            ResourceDesc desc = new ResourceDesc { Dimension = 1, Width = ( ulong )count * 8, Height = 1, DepthOrArraySize = 1, MipLevels = 1, SampleCount = 1, Layout = 1, Flags = flags };
            Guid g = IID_Resource;
            IntPtr resource = IntPtr.Zero;
            Check( $"CreateCommittedResource ( heap {heap}, {count} doubles )",
                ( ( delegate* unmanaged[ Stdcall ]<IntPtr, HeapProperties*, int, ResourceDesc*, int, IntPtr, Guid*, IntPtr*, int> )F( device, DeviceCreateCommittedResource ) )(
                    device, &properties, 0, &desc, state, IntPtr.Zero, &g, &resource ) );
            return ( resource );

        }   // end: CreateBuffer

        /// <summary>
        /// the pipeline of a kernel, created at its first use out of the embedded DXIL;
        /// the root signature comes out of the first kernel ( all kernels have the same )
        /// </summary>
        IntPtr Pipeline( string kernel )
        {
            if ( pipelines.TryGetValue( kernel, out IntPtr found ) )
                return ( found );
            byte[ ] code = Shader( kernel );
            fixed ( byte* bytes = code )
            {
                Guid g;
                if ( rootSignature == IntPtr.Zero )
                {   // root signature out of the DXIL
                    g = IID_RootSignature;
                    IntPtr signature = IntPtr.Zero;
                    Check( "CreateRootSignature", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, uint, void*, nuint, Guid*, IntPtr*, int> )F( device, DeviceCreateRootSignature ) )(
                        device, 0, bytes, ( nuint )code.Length, &g, &signature ) );
                    rootSignature = signature;

                }   // end: root signature out of the DXIL
                ComputePsoDesc desc = new ComputePsoDesc { RootSignature = rootSignature, Code = ( IntPtr )bytes, CodeSize = ( nuint )code.Length };
                g = IID_Pso;
                IntPtr pso = IntPtr.Zero;
                Check( $"CreateComputePipelineState ( {kernel} )", ( ( delegate* unmanaged[ Stdcall ]<IntPtr, ComputePsoDesc*, Guid*, IntPtr*, int> )F( device, DeviceCreateComputePipelineState ) )(
                    device, &desc, &g, &pso ) );
                pipelines[ kernel ] = pso;
                return ( pso );

            }

        }   // end: Pipeline

        /// <summary>
        /// the DXIL of a kernel out of the resources of this assembly
        /// </summary>
        static byte[ ] Shader( string kernel )
        {
            string name = $"MatrixFFN.Tools.MatrixDX.{kernel}.dxil";
            using Stream? stream = typeof( AcceleratorDX ).Assembly.GetManifestResourceStream( name );
            if ( stream == null )
                throw new InvalidOperationException(
                    $"AcceleratorDX: the kernel '{name}' is not in the assembly ( built without 'dxc.exe'? ), Abort!" );
            using MemoryStream memory = new MemoryStream( );
            stream.CopyTo( memory );
            return ( memory.ToArray( ) );

        }   // end: Shader

        static void* F( IntPtr instance, int place )
        {
            return ( ( *( void*** )instance )[ place ] );

        }   // end: F

        static void Release( IntPtr com )
        {
            if ( com != IntPtr.Zero )
                Marshal.Release( com );

        }   // end: Release

        static void Check( string step, int hr )
        {
            if ( hr < 0 )
                throw new InvalidOperationException(
                    $"AcceleratorDX: {step} failed ( 0x{hr:X8} ), Abort!" );

        }   // end: Check

    }   // end: class AcceleratorDX

}   // end: namespace MatrixFFN.Tools
